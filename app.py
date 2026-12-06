"""Gradio app for the vLLM Lecture Chatbot (Hugging Face Space)."""
from __future__ import annotations

import base64
import hmac
import json
import tempfile
import queue
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from pathlib import Path

from rag import models  # noqa: F401  (import first: sets up ZeroGPU before torch is used)
import gradio as gr

from rag import config, db
from rag.answer import answer_stream
from rag.ingest import ingest_file
from rag.parsing import guess_lecture_no
from rag.prompts import DEFAULT_PROMPT, PROMPT_SETS
from rag.retrieve import refresh_index
from rag import qlog, speech

ALL = "All lectures"
STT_TIMEOUT = 90  # seconds; the first recording may wait for the speech model to load
_STT_POOL = ThreadPoolExecutor(max_workers=2)

# Hands-free conversation runs in the browser (ui/conversation.js): voice-activity detection,
# recording, speaking the reply, and listening again.
HEAD = "<script>\n" + (Path(__file__).parent / "ui" / "conversation.js").read_text(encoding="utf-8") + "\n</script>"
CSS = """
#vllm-title h1 { color: #4ADE80 !important; }
#vllm-status .vllm-status-text { font-size: 0.95rem; padding: 2px 2px; opacity: 0.85; }
.vllm-row { align-items: flex-start !important; }
.vllm-side-btn { height: 44px !important; max-height: 44px; align-self: flex-start; }
#vllm-conv-btn { height: 44px; }
.vllm-spacer { visibility: hidden; }
#vllm-conv-btn.vllm-on { background: #dc2626 !important; color: #fff !important; border-color: #dc2626 !important; }
"""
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


def _lecture_no(choice) -> int | None:
    if choice and choice != ALL:
        return int(str(choice).split(":")[0].replace("Lecture", "").strip())
    return None


def add_user(message, history):
    """Typed question: show it in the chat and clear the box."""
    text = _text(message).strip()
    if not text:
        return gr.skip(), gr.skip()
    return "", (history or []) + [{"role": "user", "content": text}]


def answer(history, lecture_choice, prompt_choice, conv, input_mode, request: gr.Request = None):
    """Stream the reply for the last user message, log it, and (in a conversation) send a short
    spoken reply to the browser, which speaks it and then listens again."""
    history = list(history or [])
    if not history or history[-1].get("role") != "user":
        yield history, gr.skip(), "typed", False  # nothing waiting for an answer
        return
    question = _text(history[-1]["content"]).strip()
    prior = [{"role": m["role"], "content": _text(m["content"])} for m in history[:-1]]
    meta: dict = {}
    reply, error = "", ""
    try:
        for reply in answer_stream(question, prior, _lecture_no(lecture_choice), prompt_choice, meta):
            yield history + [{"role": "assistant", "content": reply}], gr.skip(), gr.skip(), gr.skip()
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
        reply = f"Sorry, something went wrong: {error}"
        yield history + [{"role": "assistant", "content": reply}], gr.skip(), gr.skip(), gr.skip()

    qlog.log_question({
        "username": getattr(request, "username", "") or "",
        "question": question, "input_mode": input_mode or "typed",
        "prompt_set": prompt_choice or DEFAULT_PROMPT, "lecture_filter": lecture_choice or ALL,
        "answer": reply, "error": error, **meta,
    })
    speak = gr.skip()
    if conv:
        said = speech.spoken_reply(question, reply) if not error else "Sorry, something went wrong. Please ask again."
        speak = _payload(said, conv=True)
    yield history + [{"role": "assistant", "content": reply}], speak, "typed", False


def _payload(text: str, conv: bool = False, end: bool = False) -> str:
    return json.dumps({"id": uuid.uuid4().hex, "text": text, "conv": conv, "end": end})


def conv_hear(audio_data_url, history):
    """One conversation turn from the browser: transcribe the recording and add it to the chat."""
    history = list(history or [])
    if not audio_data_url or not str(audio_data_url).startswith("data:"):
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()  # conversation was ended
    header, b64 = audio_data_url.split(",", 1)
    ext = ".ogg" if "ogg" in header else ".mp4" if "mp4" in header else ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as f:
        f.write(base64.b64decode(b64))
        path = f.name
    try:
        heard = _STT_POOL.submit(speech.transcribe, path).result(timeout=STT_TIMEOUT)
    except FuturesTimeout:
        return gr.skip(), gr.skip(), False, _payload("The speech model is still loading. Please try again in a moment.", conv=True)
    except Exception as e:  # noqa: BLE001
        return gr.skip(), gr.skip(), False, _payload(f"Sorry, I could not hear that. {type(e).__name__}.", conv=True)
    finally:
        Path(path).unlink(missing_ok=True)
    if not heard:
        return gr.skip(), gr.skip(), False, _payload("", conv=True)  # nothing said: listen again
    if speech.is_stop_command(heard):
        return gr.skip(), gr.skip(), False, _payload("Okay, ending the conversation. Bye!", end=True)
    return history + [{"role": "user", "content": heard}], "conversation", True, gr.skip()


def voice_to_text(audio_path, current_text):
    """Transcribe the recording into the question box (appending to anything already typed)."""
    if not audio_path:
        return gr.skip(), gr.skip(), gr.skip()
    try:
        heard = _STT_POOL.submit(speech.transcribe, audio_path).result(timeout=STT_TIMEOUT)
    except FuturesTimeout:
        gr.Warning("Speech recognition is still loading. Please try again in a minute, or type the question.")
        return gr.skip(), None, gr.skip()
    except Exception as e:  # noqa: BLE001
        gr.Warning(f"Could not transcribe the recording: {type(e).__name__}: {e}")
        return gr.skip(), None, gr.skip()
    if not heard:
        gr.Info("No speech detected. Try again a little closer to the microphone.")
        return gr.skip(), None, gr.skip()
    combined = f"{current_text.strip()} {heard}".strip() if current_text else heard
    return combined, None, "voice"  # fill the box, clear the recorder


def show_questions(admin_pw):
    if not _is_admin(admin_pw):
        return gr.update(value=[]), "Wrong admin password."
    try:
        rows = qlog.recent(200)
    except Exception as e:  # noqa: BLE001
        return gr.update(value=[]), f"Could not read the question log ({e}). Has supabase/002_questions.sql been run?"
    data = [[r["asked_at"][:19].replace("T", " "), r.get("username", ""), r.get("input_mode", ""),
             r.get("prompt_set", ""), r.get("question", ""), "yes" if r.get("not_found") else "",
             r.get("total_sec")] for r in rows]
    return data, f"{len(rows)} most recent questions."


def download_questions(admin_pw):
    if not _is_admin(admin_pw):
        return None, "Wrong admin password."
    try:
        return qlog.export_csv(), "CSV ready."
    except Exception as e:  # noqa: BLE001
        return None, f"Could not export: {e}"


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


def do_ingest(admin_pw, file, lecture_no, title, prompt_choice=DEFAULT_PROMPT, force=False):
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
            ingest_file(file, int(lecture_no), title, log=q.put, prompt_set=prompt_choice, force=bool(force))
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
        "# vLLM & SGLang Engineering — Lecture Assistant\n", elem_id="vllm-title")
    gr.Markdown(
        "Ask about the course lectures. Answers come **only** from the lecture transcripts, "
        "with the lecture and timestamp for every point."
    )
    with gr.Tab("Ask"):
        with gr.Row():
            lecture_filter = gr.Dropdown(choices=_lecture_choices(), value=ALL, label="Search in", scale=2)
            prompt_choice = gr.Dropdown(choices=PROMPT_CHOICES, value=DEFAULT_PROMPT, label="Answer style",
                                        scale=2)
        chatbot = gr.Chatbot(height=480, label="Chat", render_markdown=True)
        with gr.Row(elem_classes="vllm-row"):
            question_box = gr.Textbox(placeholder="Type your question and press Enter, or record below…",
                                      show_label=False, scale=8, autofocus=True)
            send_btn = gr.Button("Send", variant="primary", scale=1, min_width=120, elem_classes="vllm-side-btn")
        with gr.Row(elem_classes="vllm-row"):
            mic = gr.Audio(sources=["microphone"], type="filepath", format="wav", scale=8,
                           label="🎤 Dictate a question (double-press Ctrl to start/stop)", elem_id="vllm-mic")
            clear_btn = gr.Button("🗑 Clear chat", scale=1, min_width=120, elem_classes="vllm-side-btn")
        with gr.Row(elem_classes="vllm-row"):
            conv_btn = gr.Button("🎙️ Start conversation", variant="secondary", elem_id="vllm-conv-btn", scale=8)
            gr.Button("", scale=1, min_width=120, elem_classes=["vllm-side-btn", "vllm-spacer"], interactive=False)
        status = gr.HTML('<div class="vllm-status-text">Hands-free: start, ask, pause, hear the answer, '
                         'ask again. Say "stop" or press the button to finish.</div>', elem_id="vllm-status")
        speak_box = gr.Textbox(visible="hidden", elem_id="vllm-speak")
        conv_audio = gr.Textbox(visible="hidden", elem_id="vllm-audio")
        listen_btn = gr.Button("listen", visible="hidden", elem_id="vllm-listen")
        input_mode = gr.State("typed")
        conv_state = gr.State(False)
        gr.Examples(
            examples=[["What is vLLM and why is it used?", ALL, "Prompt-1"],
                      ["How does the KV cache affect memory?", ALL, "Prompt-1"],
                      ["Compare how vLLM and SGLang manage the KV cache.", ALL, "Prompt-2"],
                      ["What should I consider when a single user has many turns in a conversation?",
                       ALL, "Prompt-2"]],
            inputs=[question_box, lecture_filter, prompt_choice], label="Examples (click, then Send)",
        )

        answer_inputs = [chatbot, lecture_filter, prompt_choice, conv_state, input_mode]
        answer_outputs = [chatbot, speak_box, input_mode, conv_state]
        for trigger in (question_box.submit, send_btn.click):
            trigger(add_user, [question_box, chatbot], [question_box, chatbot], queue=False) \
                .then(answer, answer_inputs, answer_outputs)
        mic.stop_recording(voice_to_text, [mic, question_box], [question_box, mic, input_mode])

        # Hands-free conversation loop (browser side in ui/conversation.js).
        conv_btn.click(None, None, None, js="() => { window.vllmConv.toggle(); }")
        listen_btn.click(conv_hear, [conv_audio, chatbot], [chatbot, input_mode, conv_state, speak_box],
                         js="async (a, h) => [await window.vllmConv.listen(), h]") \
            .then(answer, answer_inputs, answer_outputs)
        speak_box.change(None, speak_box, None, js="(p) => { window.vllmConv.speak(p); }")
        clear_btn.click(lambda: ([], "typed", False), None, [chatbot, input_mode, conv_state])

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
                up_force = gr.Checkbox(value=False, label="Re-index even if unchanged",
                                       info="Redo chunking and section titles for a file that is already indexed")
                up_btn = gr.Button("Index lecture", variant="primary")
        up_log = gr.Textbox(label="Progress", lines=10, interactive=False)
        table = gr.Dataframe(headers=["Lecture", "Title", "File", "Chunks", "Indexed at"],
                             value=lectures_table, interactive=False)
        with gr.Row():
            del_no = gr.Number(label="Lecture number to delete", precision=0)
            del_btn = gr.Button("Delete lecture", variant="stop")

        with gr.Accordion("Question log (every question asked in the app)", open=False):
            with gr.Row():
                q_show = gr.Button("Show recent questions")
                q_csv = gr.Button("Download all as CSV")
            q_status = gr.Markdown()
            q_table = gr.Dataframe(headers=["Asked at (UTC)", "User", "Input", "Prompt", "Question",
                                            "Not found", "Seconds"], interactive=False, wrap=True)
            q_file = gr.File(label="CSV", interactive=False)

        up_file.change(suggest_number, up_file, up_no)
        q_show.click(show_questions, admin_pw, [q_table, q_status])
        q_csv.click(download_questions, admin_pw, [q_file, q_status])
        up_btn.click(do_ingest, [admin_pw, up_file, up_no, up_title, up_prompt, up_force],
                     [up_log, table, lecture_filter])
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
        head=HEAD,
        css=CSS,
    )
