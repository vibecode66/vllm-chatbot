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
  // Warm delivery: one sentence at a time with a short pause between, shown on screen as it is said.
  rate: 0.95,
  pitch: 1.05,
  pauseMs: 450,

  pickVoice() {
    const synth = window.speechSynthesis;
    const vs = synth.getVoices().filter((v) => v.lang && v.lang.toLowerCase().startsWith('en'));
    const warm = /(aria|jenny|ava|emma|libby|sonia|natasha|michelle|samantha|google us english|google uk english female)/i;
    return vs.find((v) => /natural|neural/i.test(v.name) && warm.test(v.name))
        || vs.find((v) => /natural|neural/i.test(v.name))
        || vs.find((v) => warm.test(v.name))
        || vs.find((v) => /google/i.test(v.name))
        || vs.find((v) => v.default) || vs[0] || null;
  },

  async sayOne(text, voice) {
    const synth = window.speechSynthesis;
    await new Promise((resolve) => {
      const u = new SpeechSynthesisUtterance(text);
      if (voice) u.voice = voice;
      u.rate = this.rate;
      u.pitch = this.pitch;
      let finished = false;
      const done = () => { if (!finished) { finished = true; clearInterval(poll); resolve(); } };
      u.onend = done;
      u.onerror = done;
      synth.speak(u);
      // onend is unreliable in some browsers: also poll, with a length-based safety limit.
      const t0 = performance.now();
      const limit = 2000 + text.length * 120;
      const poll = setInterval(() => {
        const elapsed = performance.now() - t0;
        if ((elapsed > 300 && !synth.speaking && !synth.pending) || elapsed > limit) done();
      }, 100);
    });
  },

  async speak(payload) {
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
    if (!synth.getVoices().length) {   // voices load late in some browsers
      await new Promise((r) => { synth.onvoiceschanged = () => { synth.onvoiceschanged = null; r(); }; setTimeout(r, 400); });
    }
    const voice = this.pickVoice();
    const sentences = (p.text.match(/[^.!?]+[.!?]*/g) || [p.text]).map((x) => x.trim()).filter(Boolean);
    for (let i = 0; i < sentences.length; i++) {
      if (!this.active && !p.end) return;          // ended while speaking
      this.status(`🔊 ${sentences[i]}`);
      await this.sayOne(sentences[i], voice);
      if (i < sentences.length - 1) await new Promise((r) => setTimeout(r, this.pauseMs));
    }
    if (this.active || p.end) after();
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
