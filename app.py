"""Gradio app for the vLLM Lecture Chatbot (Hugging Face Space)."""
from __future__ import annotations

import hmac
import queue
import threading
from pathlib import Path

from rag import models  # noqa: F401  (import first: sets up ZeroGPU before torch is used)
import gradio as gr

from rag import config, db
from rag.answer import answer_stream
from rag.ingest import ingest_file
from rag.parsing import guess_lecture_no
from rag.prompts import DEFAULT_PROMPT, PROMPT_SETS
from rag.retrieve import refresh_index
from rag import speech

ALL = "All lectures"
PROMPT_CHOICES = [(v["label"], k) for k, v in PROMPT_SETS.items()]


def _text(content) -> str:
    """Gradio message content may be a string or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    if isinstance(content, dict):
        return content.get("text", "")
    return str(content or "")


def _lecture_choices() -> list[str]:
    try:
        return [ALL] + [f"Lecture {l['lecture_no']}: {l['title']}" for l in db.list_lectures()]
    except Exception:  # noqa: BLE001
        return [ALL]


def chat(message, history, lecture_choice, prompt_choice=DEFAULT_PROMPT):
    question = _text(message).strip()
    if not question:
        yield "Please type a question."
        return
    hist = [{"role": m["role"], "content": _text(m["content"])} for m in (history or [])]
    lecture_no = None
    if lecture_choice and lecture_choice != ALL:
        lecture_no = int(lecture_choice.split(":")[0].replace("Lecture", "").strip())
    try:
        yield from answer_stream(question, hist, lecture_no, prompt_choice)
    except Exception as e:  # noqa: BLE001
        yield f"Sorry, something went wrong: {type(e).__name__}: {e}"


def voice_to_text(audio_path, current_text):
    """Transcribe the recording into the question box (appending to anything already typed)."""
    if not audio_path:
        return gr.update(), gr.update()
    try:
        heard = speech.transcribe(audio_path)
    except Exception as e:  # noqa: BLE001
        gr.Warning(f"Could not transcribe the recording: {type(e).__name__}: {e}")
        return gr.update(), None
    if not heard:
        gr.Info("No speech detected. Try again a little closer to the microphone.")
        return gr.update(), None
    combined = f"{current_text.strip()} {heard}".strip() if current_text else heard
    return combined, None  # fill the box, clear the recorder for the next question


def _is_admin(pw: str) -> bool:
    return bool(config.ADMIN_PASSWORD) and hmac.compare_digest(pw or "", config.ADMIN_PASSWORD)


def lectures_table():
    try:
        return [[l["lecture_no"], l["title"], l["source_file"], l["num_chunks"], l["created_at"][:16]]
                for l in db.list_lectures()]
    except Exception as e:  # noqa: BLE001
        return [[None, f"Database error: {e}", "", None, ""]]


def suggest_number(file):
    if not file:
        return gr.update()
    n = guess_lecture_no(Path(file).name)
    return gr.update(value=n) if n is not None else gr.update()


def do_ingest(admin_pw, file, lecture_no, title, prompt_choice=DEFAULT_PROMPT):
    if not _is_admin(admin_pw):
        yield "Wrong admin password.", gr.update(), gr.update()
        return
    if not file:
        yield "Choose a .docx or .txt transcript first.", gr.update(), gr.update()
        return
    if lecture_no is None:
        yield "Enter the lecture number.", gr.update(), gr.update()
        return

    logs: list[str] = []
    q: queue.Queue = queue.Queue()
    result: dict = {}

    def work():
        try:
            ingest_file(file, int(lecture_no), title, log=q.put, prompt_set=prompt_choice)
            n = refresh_index()
            q.put(f"Search index refreshed ({n} chunks across all lectures).")
        except Exception as e:  # noqa: BLE001
            result["error"] = e
            q.put(f"ERROR: {type(e).__name__}: {e}")
        finally:
            q.put(None)

    threading.Thread(target=work, daemon=True).start()
    while True:
        line = q.get()
        if line is None:
            break
        logs.append(line)
        yield "\n".join(logs), gr.update(), gr.update()
    yield "\n".join(logs), lectures_table(), gr.update(choices=_lecture_choices(), value=ALL)


def do_delete(admin_pw, lecture_no):
    if not _is_admin(admin_pw):
        return "Wrong admin password.", gr.update(), gr.update()
    if lecture_no is None:
        return "Enter the lecture number to delete.", gr.update(), gr.update()
    db.delete_lecture(int(lecture_no))
    n = refresh_index()
    return (f"Deleted Lecture {int(lecture_no)}. Index now has {n} chunks.", lectures_table(),
            gr.update(choices=_lecture_choices(), value=ALL))


def login(username: str, password: str) -> bool:
    # Any username; the shared class password (or the admin password) opens the app.
    return any(p and hmac.compare_digest(password or "", p)
               for p in (config.APP_PASSWORD, config.ADMIN_PASSWORD))


with gr.Blocks(title="vLLM Lecture Assistant") as demo:
    gr.Markdown(
        "# vLLM & SGLang Engineering — Lecture Assistant\n"
        "Ask about the course lectures. Answers come **only** from the lecture transcripts, "
        "with the lecture and timestamp for every point."
    )
    with gr.Tab("Ask"):
        with gr.Row():
            lecture_filter = gr.Dropdown(choices=_lecture_choices(), value=ALL, label="Search in", scale=1)
            prompt_choice = gr.Dropdown(choices=PROMPT_CHOICES, value=DEFAULT_PROMPT, label="Answer style",
                                        scale=1)
        mic = gr.Audio(sources=["microphone"], type="filepath", format="wav",
                       label="🎤 Speak your question — it appears in the box below; check it, then press Enter")
        question_box = gr.Textbox(placeholder="Type your question, or use the microphone above…",
                                  show_label=False, scale=7, autofocus=True, render=False)
        gr.ChatInterface(
            fn=chat,
            textbox=question_box,
            additional_inputs=[lecture_filter, prompt_choice],
            examples=[["What is vLLM and why is it used?", ALL, "Prompt-1"],
                      ["How does the KV cache affect memory?", ALL, "Prompt-1"],
                      ["Compare how vLLM and SGLang manage the KV cache.", ALL, "Prompt-2"],
                      ["What should I consider when a single user has many turns in a conversation?",
                       ALL, "Prompt-2"]],
            fill_height=True,
        )
    with gr.Tab("Admin"):
        gr.Markdown("Upload a lecture transcript (.docx or .txt, every line ending in HH:MM:SS). "
                    "Re-uploading the same lecture number replaces it.")
        admin_pw = gr.Textbox(label="Admin password", type="password")
        with gr.Row():
            up_file = gr.File(label="Transcript", file_types=[".docx", ".txt"], type="filepath")
            with gr.Column():
                up_no = gr.Number(label="Lecture number", precision=0)
                up_title = gr.Textbox(label="Title (optional — taken from the file header if empty)")
                up_prompt = gr.Dropdown(choices=PROMPT_CHOICES, value=DEFAULT_PROMPT,
                                        label="Prompt for section titles and summaries")
                up_btn = gr.Button("Index lecture", variant="primary")
        up_log = gr.Textbox(label="Progress", lines=10, interactive=False)
        table = gr.Dataframe(headers=["Lecture", "Title", "File", "Chunks", "Indexed at"],
                             value=lectures_table, interactive=False)
        with gr.Row():
            del_no = gr.Number(label="Lecture number to delete", precision=0)
            del_btn = gr.Button("Delete lecture", variant="stop")

        up_file.change(suggest_number, up_file, up_no)
        mic.stop_recording(voice_to_text, [mic, question_box], [question_box, mic])
        up_btn.click(do_ingest, [admin_pw, up_file, up_no, up_title, up_prompt], [up_log, table, lecture_filter])
        del_btn.click(do_delete, [admin_pw, del_no], [up_log, table, lecture_filter])


def _startup():
    try:
        refresh_index()
    except Exception as e:  # noqa: BLE001
        print(f"Index not loaded yet: {e}")
    try:
        models.warmup()
    except Exception as e:  # noqa: BLE001
        print(f"Model warmup failed: {e}")
    try:
        speech.warmup()
    except Exception as e:  # noqa: BLE001
        print(f"Speech model warmup failed: {e}")


threading.Thread(target=_startup, daemon=True).start()

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(
        auth=login if (config.APP_PASSWORD or config.ADMIN_PASSWORD) else None,
        auth_message="Enter any username and the class password.",
        ssr_mode=False,
    )
