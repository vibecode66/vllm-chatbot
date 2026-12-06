// Hands-free voice conversation for the lecture chatbot.
// Start -> listen until the student pauses -> send audio -> show + speak a short reply -> listen again.
// End (button or saying "stop"/"goodbye") finishes. The mic is off while the assistant speaks.
window.vllmConv = {
  active: false,
  stream: null,
  ctx: null,
  timer: null,
  silenceMs: 1300,   // pause length that ends a question
  idleMs: 20000,     // restart quietly if nobody speaks for this long
  maxMs: 60000,      // longest single question

  setButton(on) {
    const b = document.querySelector('#vllm-conv-btn');
    if (!b) return;
    b.textContent = on ? '⏹ End conversation' : '🎙️ Start conversation';
    b.classList.toggle('vllm-on', on);
  },

  toggle() { if (this.active) this.stop(); else this.start(); },

  status(text) {
    const el = document.querySelector('#vllm-status');
    if (el) el.innerHTML = `<div class="vllm-status-text">${text}</div>`;
  },

  clickListen() {
    const btn = document.querySelector('#vllm-listen button') || document.querySelector('#vllm-listen');
    if (btn) btn.click();
  },

  async start() {
    if (this.active) return;
    try {
      this.stream = this.stream || await navigator.mediaDevices.getUserMedia(
        {audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true}});
    } catch (e) {
      this.status('⚠️ Microphone blocked. Allow microphone access for this site and press Start again.');
      return;
    }
    this.ctx = this.ctx || new (window.AudioContext || window.webkitAudioContext)();
    await this.ctx.resume();
    this.active = true;
    this.setButton(true);
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    this.clickListen();
  },

  stop(message) {
    this.active = false;
    this.setButton(false);
    clearTimeout(this.timer);
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    this.status(message || 'Conversation ended. Press <b>Start conversation</b> to talk again.');
  },

  // Record one spoken question; resolves to a data: URL with the audio ("" if the conversation ended).
  async listen() {
    if (!this.active || !this.stream) return '';
    this.status('🎙️ Listening… ask your question, then pause.');
    const src = this.ctx.createMediaStreamSource(this.stream);
    const an = this.ctx.createAnalyser();
    an.fftSize = 2048;
    src.connect(an);
    const buf = new Float32Array(an.fftSize);
    const rec = new MediaRecorder(this.stream);
    const chunks = [];
    rec.ondataavailable = (e) => { if (e.data && e.data.size) chunks.push(e.data); };
    rec.start(100);
    const t0 = performance.now();
    let noise = 0.01, calib = [], started = false, lastVoice = 0;

    return await new Promise((resolve) => {
      const cleanup = () => { clearTimeout(this.timer); try { src.disconnect(); } catch (e) {} };
      const finish = () => {
        rec.onstop = async () => {
          cleanup();
          const blob = new Blob(chunks, {type: rec.mimeType || 'audio/webm'});
          const dataUrl = await new Promise((r) => {
            const fr = new FileReader(); fr.onload = () => r(fr.result); fr.readAsDataURL(blob);
          });
          this.status('💭 Thinking…');
          resolve(dataUrl);
        };
        rec.stop();
      };
      const abandon = (next) => {
        rec.onstop = () => { cleanup(); resolve(next ? this.listen() : ''); };
        rec.stop();
      };
      const tick = () => {
        if (!this.active) { abandon(false); return; }
        an.getFloatTimeDomainData(buf);
        let s = 0; for (let i = 0; i < buf.length; i++) s += buf[i] * buf[i];
        const rms = Math.sqrt(s / buf.length);
        const now = performance.now();
        if (now - t0 < 400) {                       // measure background noise first
          calib.push(rms);
          noise = Math.max(0.006, calib.reduce((a, b) => a + b, 0) / calib.length);
        } else {
          const threshold = Math.max(0.015, noise * 3);
          if (rms > threshold) {
            if (!started) { started = true; this.status('🎙️ Hearing you…'); }
            lastVoice = now;
          }
          if (started && (now - lastVoice > this.silenceMs || now - t0 > this.maxMs)) { finish(); return; }
          if (!started && now - t0 > this.idleMs) { abandon(true); return; }
        }
        this.timer = setTimeout(tick, 50);
      };
      tick();
    });
  },

  // Speak the assistant's reply, then listen again if the conversation is still on.
  speak(payload) {
    if (!payload) return;
    let p;
    try { p = JSON.parse(payload); } catch (e) { return; }
    const synth = window.speechSynthesis;
    const after = () => {
      if (p.end) { this.stop('Conversation ended. Press <b>Start conversation</b> to talk again.'); return; }
      if (p.conv && this.active) this.clickListen();
    };
    if (!p.text || !synth) { after(); return; }
    synth.cancel();
    this.status('🔊 Speaking… (press <b>End conversation</b> to stop)');
    const pick = () => {
      const vs = synth.getVoices().filter((v) => v.lang && v.lang.toLowerCase().startsWith('en'));
      return vs.find((v) => /natural|neural/i.test(v.name)) || vs.find((v) => /google/i.test(v.name))
          || vs.find((v) => v.default) || vs[0] || null;
    };
    const run = () => {
      const voice = pick();
      const parts = p.text.match(/[^.!?]+[.!?]*/g) || [p.text];
      for (const part of parts) {
        const t = part.trim(); if (!t) continue;
        const u = new SpeechSynthesisUtterance(t);
        if (voice) u.voice = voice;
        u.rate = 1.0;
        synth.speak(u);
      }
      // Poll instead of relying on onend (unreliable in some browsers).
      const started = performance.now();
      const wait = setInterval(() => {
        if ((!synth.speaking && !synth.pending && performance.now() - started > 300) || !this.active && !p.end) {
          clearInterval(wait);
          if (this.active || p.end) after();
        }
      }, 200);
    };
    if (synth.getVoices().length) { run(); return; }
    let done = false;
    const go = () => { if (!done) { done = true; synth.onvoiceschanged = null; run(); } };
    synth.onvoiceschanged = go;
    setTimeout(go, 400);
  },
};

// Double-press Ctrl: start/stop the dictation recorder (the 🎤 box under the question box).
(() => {
  let last = 0;
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Control' || e.repeat) return;
    const now = performance.now();
    if (now - last < 400) {
      last = 0;
      const mic = document.querySelector('#vllm-mic');
      if (!mic) return;
      const btn = [...mic.querySelectorAll('button')].find((b) => /record|stop/i.test(b.textContent || b.ariaLabel || ''));
      if (btn) btn.click();
    } else {
      last = now;
    }
  });
})();
