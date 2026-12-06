"""Gradio app for the vLLM Lecture Chatbot (Hugging Face Space)."""
from __future__ import annotations

import hmac
import json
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

# Browser text-to-speech: reads the answer aloud sentence by sentence (avoids Chrome's cut-off on
# long utterances) with the best English voice available (Edge/Windows "Natural" voices, Google...).
SPEAK_JS = """
(payload) => {
  if (!payload || !window.speechSynthesis) return;
  const {text} = JSON.parse(payload);
  const synth = window.speechSynthesis;
  synth.cancel();
  const pick = () => {
    const vs = synth.getVoices().filter(v => v.lang && v.lang.toLowerCase().startsWith('en'));
    return vs.find(v => /natural|neural/i.test(v.name)) || vs.find(v => /google/i.test(v.name))
        || vs.find(v => v.default) || vs[0] || null;
  };
  const speak = () => {
    const voice = pick();
    const parts = text.match(/[^.!?]+[.!?]*/g) || [text];
    for (const p of parts) {
      const s = p.trim(); if (!s) continue;
      const u = new SpeechSynthesisUtterance(s);
      if (voice) u.voice = voice;
      u.rate = 1.0;
      synth.speak(u);
    }
  };
  if (synth.getVoices().length) { speak(); return; }
  // Voices load late in some browsers: wait briefly, then speak with the default voice anyway.
  let done = false;
  const go = () => { if (!done) { done = true; synth.onvoiceschanged = null; speak(); } };
  synth.onvoiceschanged = go;
  setTimeout(go, 400);
}
"""
STOP_JS = "() => { if (window.speechSynthesis) window.speechSynthesis.cancel(); }"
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


def answer(history, lecture_choice, prompt_choice, voice_on, input_mode, request: gr.Request = None):
    """Stream the assistant's reply for the last user message; log it; queue it for reading aloud."""
    history = list(history or [])
    if not history or history[-1].get("role") != "user":
        yield history, gr.skip(), "typed"  # nothing waiting for an answer
        return
    question = _text(history[-1]["content"]).strip()
    prior = [{"role": m["role"], "content": _text(m["content"])} for m in history[:-1]]
    meta: dict = {}
    reply, error = "", ""
    try:
        for reply in answer_stream(question, prior, _lecture_no(lecture_choice), prompt_choice, meta):
            yield history + [{"role": "assistant", "content": reply}], gr.skip(), gr.skip()
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"
        reply = f"Sorry, something went wrong: {error}"
        yield history + [{"role": "assistant", "content": reply}], gr.skip(), gr.skip()

    qlog.log_question({
        "username": getattr(request, "username", "") or "",
        "question": question, "input_mode": input_mode or "typed",
        "prompt_set": prompt_choice or DEFAULT_PROMPT, "lecture_filter": lecture_choice or ALL,
        "answer": reply, "error": error, **meta,
    })
    speak = gr.skip()
    if voice_on and reply:
        speak = json.dumps({"id": uuid.uuid4().hex, "text": speech.speakable(reply)})
    yield history + [{"role": "assistant", "content": reply}], speak, "typed"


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


def auto_send(voice_on, text, history):
    """In voice mode, send the transcribed question right away."""
    if voice_on and (text or "").strip():
        return add_user(text, history)
    return gr.skip(), gr.skip()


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
            lecture_filter = gr.Dropdown(choices=_lecture_choices(), value=ALL, label="Search in", scale=2)
            prompt_choice = gr.Dropdown(choices=PROMPT_CHOICES, value=DEFAULT_PROMPT, label="Answer style",
                                        scale=2)
            voice_on = gr.Checkbox(value=False, label="🔊 Voice mode",
                                   info="Sends right after you stop recording and reads the answer aloud",
                                   scale=1)
        chatbot = gr.Chatbot(height=520, label="Chat", render_markdown=True)
        with gr.Row():
            question_box = gr.Textbox(placeholder="Type your question and press Enter, or record below…",
                                      show_label=False, scale=8, autofocus=True)
            send_btn = gr.Button("Send", variant="primary", scale=1)
        with gr.Row():
            mic = gr.Audio(sources=["microphone"], type="filepath", format="wav", scale=4,
                           label="🎤 Speak your question (voice mode off: check the text, then press Enter)")
            with gr.Column(scale=1):
                stop_btn = gr.Button("⏹ Stop reading aloud")
                clear_btn = gr.Button("🗑 Clear chat")
        speak_box = gr.Textbox(visible=False)
        input_mode = gr.State("typed")
        gr.Examples(
            examples=[["What is vLLM and why is it used?", ALL, "Prompt-1"],
                      ["How does the KV cache affect memory?", ALL, "Prompt-1"],
                      ["Compare how vLLM and SGLang manage the KV cache.", ALL, "Prompt-2"],
                      ["What should I consider when a single user has many turns in a conversation?",
                       ALL, "Prompt-2"]],
            inputs=[question_box, lecture_filter, prompt_choice], label="Examples (click, then Send)",
        )

        answer_inputs = [chatbot, lecture_filter, prompt_choice, voice_on, input_mode]
        answer_outputs = [chatbot, speak_box, input_mode]
        for trigger in (question_box.submit, send_btn.click):
            trigger(add_user, [question_box, chatbot], [question_box, chatbot], queue=False) \
                .then(answer, answer_inputs, answer_outputs)
        mic.stop_recording(voice_to_text, [mic, question_box], [question_box, mic, input_mode]) \
            .then(auto_send, [voice_on, question_box, chatbot], [question_box, chatbot], queue=False) \
            .then(answer, answer_inputs, answer_outputs)
        speak_box.change(None, speak_box, None, js=SPEAK_JS)
        stop_btn.click(None, None, None, js=STOP_JS)
        mic.start_recording(None, None, None, js=STOP_JS)  # stop reading when the student speaks
        clear_btn.click(lambda: ([], "typed"), None, [chatbot, input_mode], js=STOP_JS)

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
