/* SOKOVIA-4 // procedural audio. Pure Web Audio, no sample files.
 * Exposes window.SokoviaAudio (see sim/CONTRACT.md §7). Muted by default.
 */
(function (root) {
  'use strict';

  function SokoviaAudio() {
    if (!(this instanceof SokoviaAudio)) return new SokoviaAudio();
    this.enabled = false;
    this.volume = 0.6;
    this.ctx = null;
    this.master = null;
    this._noise = null;
    this._crushCurve = null;
    this._lastPlay = {};
  }

  var P = SokoviaAudio.prototype;

  // ------------------------------------------------------------ lifecycle
  P._ensure = function () {
    if (this.ctx) return this.ctx;
    var AC = root.AudioContext || root.webkitAudioContext;
    if (!AC) return null;
    var ctx = new AC();
    var comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -16; comp.knee.value = 10; comp.ratio.value = 5;
    comp.attack.value = 0.003; comp.release.value = 0.18;
    var master = ctx.createGain();
    master.gain.value = 0;
    master.connect(comp); comp.connect(ctx.destination);
    // shared echo bus (sonar tail)
    var delay = ctx.createDelay(1.0), fb = ctx.createGain(), wet = ctx.createGain(), lp = ctx.createBiquadFilter();
    delay.delayTime.value = 0.27; fb.gain.value = 0.32; wet.gain.value = 0.45;
    lp.type = 'lowpass'; lp.frequency.value = 2400;
    delay.connect(lp); lp.connect(fb); fb.connect(delay); lp.connect(wet); wet.connect(master);
    this.ctx = ctx; this.master = master; this.echo = delay;
    // noise buffer
    var len = ctx.sampleRate * 2, buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
    for (var i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
    this._noise = buf;
    // bitcrush staircase curve
    var n = 4096, curve = new Float32Array(n), steps = 6;
    for (var j = 0; j < n; j++) { var x = j / (n - 1) * 2 - 1; curve[j] = Math.round(x * steps) / steps; }
    this._crushCurve = curve;
    var sat = new Float32Array(n);
    for (var k = 0; k < n; k++) { var xs = k / (n - 1) * 2 - 1; sat[k] = Math.tanh(xs * 3.2); }
    this._satCurve = sat;
    return ctx;
  };

  P.setEnabled = function (on) {
    this.enabled = !!on;
    var ctx = this._ensure();
    if (!ctx) return this.enabled;
    if (this.enabled && ctx.state === 'suspended' && ctx.resume) ctx.resume();
    var now = ctx.currentTime;
    this.master.gain.cancelScheduledValues(now);
    this.master.gain.setValueAtTime(this.master.gain.value, now);
    this.master.gain.linearRampToValueAtTime(this.enabled ? this.volume : 0, now + 0.06);
    return this.enabled;
  };
  P.toggle = function () { return this.setEnabled(!this.enabled); };
  P.isEnabled = function () { return this.enabled; };
  P.setVolume = function (v) {
    this.volume = Math.max(0, Math.min(1, Number(v) || 0));
    if (this.enabled && this.master) this.master.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.03);
  };

  P._ready = function (key, minGap) {
    if (!this.enabled) return null;
    var ctx = this._ensure();
    if (!ctx) return null;
    if (ctx.state === 'suspended' && ctx.resume) ctx.resume();
    if (key) {
      var now = ctx.currentTime;
      if (this._lastPlay[key] && now - this._lastPlay[key] < (minGap || 0.04)) return null;
      this._lastPlay[key] = now;
    }
    return ctx;
  };

  // ------------------------------------------------------------ primitives
  P._env = function (param, t0, peak, a, d, floor) {
    param.cancelScheduledValues(t0);
    param.setValueAtTime(0.0001, t0);
    param.linearRampToValueAtTime(peak, t0 + a);
    param.exponentialRampToValueAtTime(Math.max(floor || 0.0001, 0.0001), t0 + a + d);
  };

  P._tone = function (o) {
    // o: {type, f0, f1, t, dur, gain, a, dest, detune, fCurve}
    var ctx = this.ctx, osc = ctx.createOscillator(), g = ctx.createGain();
    osc.type = o.type || 'sine';
    var t = o.t, dur = o.dur;
    osc.frequency.setValueAtTime(o.f0, t);
    if (o.f1) {
      if (o.lin) osc.frequency.linearRampToValueAtTime(o.f1, t + dur);
      else osc.frequency.exponentialRampToValueAtTime(Math.max(1, o.f1), t + (o.glide || dur));
    }
    if (o.detune) osc.detune.value = o.detune;
    this._env(g.gain, t, o.gain || 0.3, o.a || 0.004, dur);
    osc.connect(g); g.connect(o.dest || this.master);
    osc.start(t); osc.stop(t + (o.a || 0.004) + dur + 0.05);
    return { osc: osc, gain: g };
  };

  P._noiseBurst = function (o) {
    // o: {t, dur, gain, type, f0, f1, q, a, dest}
    var ctx = this.ctx, src = ctx.createBufferSource(), f = ctx.createBiquadFilter(), g = ctx.createGain();
    src.buffer = this._noise;
    src.loop = true;
    f.type = o.type || 'bandpass';
    f.frequency.setValueAtTime(o.f0 || 1000, o.t);
    if (o.f1) f.frequency.exponentialRampToValueAtTime(Math.max(20, o.f1), o.t + o.dur);
    f.Q.value = o.q == null ? 1 : o.q;
    this._env(g.gain, o.t, o.gain || 0.2, o.a || 0.002, o.dur);
    src.connect(f); f.connect(g); g.connect(o.dest || this.master);
    var off = Math.random() * 1.5;
    src.start(o.t, off); src.stop(o.t + (o.a || 0.002) + o.dur + 0.05);
    return g;
  };

  P._shaper = function (curve, dest) {
    var ws = this.ctx.createWaveShaper();
    ws.curve = curve; ws.oversample = 'none';
    ws.connect(dest || this.master);
    return ws;
  };

  // ------------------------------------------------------------ sounds
  // mechanical toggle: contact click + latch thunk
  P.playSwitch = function () {
    var ctx = this._ready('switch', 0.05); if (!ctx) return;
    var t = ctx.currentTime + 0.005;
    this._noiseBurst({ t: t, dur: 0.012, gain: 0.35, type: 'highpass', f0: 2600, q: 0.7 });
    this._tone({ type: 'sine', f0: 160, f1: 55, t: t, dur: 0.06, gain: 0.35 });
    this._noiseBurst({ t: t + 0.042, dur: 0.009, gain: 0.18, type: 'bandpass', f0: 4200, q: 2 });
    this._tone({ type: 'triangle', f0: 2100, t: t + 0.042, dur: 0.02, gain: 0.05 });
  };

  // sonar ping with echo tail
  P.playPing = function (pitch) {
    var ctx = this._ready('ping', 0.08); if (!ctx) return;
    var t = ctx.currentTime + 0.01, f = pitch || 1180;
    var a = this._tone({ type: 'sine', f0: f, t: t, dur: 1.1, gain: 0.26, a: 0.003 });
    a.gain.connect(this.echo);
    this._tone({ type: 'sine', f0: f * 2.01, t: t, dur: 0.25, gain: 0.05 });
    this._noiseBurst({ t: t, dur: 0.02, gain: 0.08, type: 'bandpass', f0: f, q: 6 });
  };

  // shield harmonic chord (A major add9, slow bloom, shimmer)
  P.playShield = function (rising) {
    var ctx = this._ready('shield', 0.15); if (!ctx) return;
    var t = ctx.currentTime + 0.01;
    var lp = ctx.createBiquadFilter();
    lp.type = 'lowpass'; lp.Q.value = 3;
    lp.frequency.setValueAtTime(600, t);
    lp.frequency.exponentialRampToValueAtTime(4200, t + 0.5);
    lp.frequency.exponentialRampToValueAtTime(900, t + 1.9);
    lp.connect(this.master);
    var notes = [220, 329.63, 440, 554.37, 659.25, 987.77];
    for (var i = 0; i < notes.length; i++) {
      var st = t + (rising ? i * 0.06 : i * 0.012);
      this._tone({ type: i % 2 ? 'triangle' : 'sine', f0: notes[i], t: st, dur: 1.7 - i * 0.1, gain: 0.07, a: 0.08, detune: (i % 2 ? 6 : -6), dest: lp });
      this._tone({ type: 'sine', f0: notes[i] * 1.003, t: st, dur: 1.5, gain: 0.03, a: 0.12, dest: lp });
    }
    var s = this._tone({ type: 'sine', f0: 1760, t: t + 0.05, dur: 0.6, gain: 0.025, a: 0.2 });
    s.gain.connect(this.echo);
  };

  // turret dual lock beep + suppressive burst
  P.playTurretLock = function (fire) {
    var ctx = this._ready('turret', 0.1); if (!ctx) return;
    var t = ctx.currentTime + 0.01;
    this._tone({ type: 'square', f0: 1760, t: t, dur: 0.055, gain: 0.08, a: 0.002 });
    this._tone({ type: 'square', f0: 1760, t: t + 0.11, dur: 0.055, gain: 0.08, a: 0.002 });
    this._tone({ type: 'square', f0: 2349, t: t + 0.22, dur: 0.11, gain: 0.07, a: 0.002 });
    if (fire === false) return;
    var sat = this._shaper(this._satCurve);
    for (var i = 0; i < 14; i++) {
      var st = t + 0.45 + i * 0.075;
      this._noiseBurst({ t: st, dur: 0.05, gain: 0.32, type: 'bandpass', f0: 1400 + Math.random() * 600, q: 0.9, dest: sat });
      this._tone({ type: 'triangle', f0: 180, f1: 60, t: st, dur: 0.06, gain: 0.22, dest: sat });
    }
  };

  // deep sub-bass plasma/EMP: 0.25s charge whine -> sub drop + saturated blast + crackle tail
  P.playEMP = function () {
    var ctx = this._ready('emp', 0.3); if (!ctx) return;
    var t = ctx.currentTime + 0.01;
    var lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.value = 3000; lp.connect(this.master);
    this._tone({ type: 'sawtooth', f0: 180, f1: 2400, t: t, dur: 0.25, glide: 0.25, gain: 0.07, a: 0.2, dest: lp });
    this._tone({ type: 'sine', f0: 90, f1: 720, t: t, dur: 0.25, glide: 0.25, gain: 0.08, a: 0.2 });
    var b = t + 0.27;
    var sat = this._shaper(this._satCurve);
    this._tone({ type: 'sine', f0: 110, f1: 26, t: b, dur: 1.6, glide: 0.9, gain: 0.95, a: 0.004 });
    this._tone({ type: 'sine', f0: 55, f1: 30, t: b, dur: 1.9, glide: 1.4, gain: 0.5, a: 0.01 });
    this._noiseBurst({ t: b, dur: 1.1, gain: 0.55, type: 'lowpass', f0: 2600, f1: 90, q: 0.6, dest: sat });
    this._noiseBurst({ t: b, dur: 0.25, gain: 0.3, type: 'highpass', f0: 3000, q: 0.5 });
    for (var i = 0; i < 9; i++) {
      this._noiseBurst({ t: b + 0.2 + Math.random() * 0.9, dur: 0.02, gain: 0.08, type: 'bandpass', f0: 2500 + Math.random() * 3000, q: 4 });
    }
  };

  // grid seizure: rising mains hum + electrical crackle
  P.playSurge = function () {
    var ctx = this._ready('surge', 0.3); if (!ctx) return;
    var t = ctx.currentTime + 0.01;
    var sat = this._shaper(this._satCurve);
    this._tone({ type: 'sawtooth', f0: 50, f1: 120, t: t, dur: 1.2, glide: 0.9, gain: 0.18, a: 0.15, dest: sat });
    this._tone({ type: 'square', f0: 100, f1: 240, t: t, dur: 1.0, glide: 0.9, gain: 0.05, a: 0.15, dest: sat });
    this._noiseBurst({ t: t + 0.1, dur: 0.9, gain: 0.2, type: 'bandpass', f0: 900, f1: 3200, q: 1.5 });
    for (var i = 0; i < 12; i++) {
      this._noiseBurst({ t: t + Math.random() * 1.1, dur: 0.015, gain: 0.14, type: 'highpass', f0: 3500, q: 0.7 });
    }
  };

  // power-down: descending sweep + relay clunk
  P.playPowerDown = function () {
    var ctx = this._ready('pdown', 0.3); if (!ctx) return;
    var t = ctx.currentTime + 0.01;
    var lp = ctx.createBiquadFilter(); lp.type = 'lowpass'; lp.frequency.setValueAtTime(2200, t);
    lp.frequency.exponentialRampToValueAtTime(200, t + 0.9); lp.connect(this.master);
    this._tone({ type: 'sawtooth', f0: 420, f1: 48, t: t, dur: 0.95, glide: 0.9, gain: 0.16, dest: lp });
    this._tone({ type: 'sine', f0: 880, f1: 110, t: t, dur: 0.7, gain: 0.05 });
    this._noiseBurst({ t: t + 0.9, dur: 0.03, gain: 0.3, type: 'lowpass', f0: 600, q: 0.7 });
    this._tone({ type: 'sine', f0: 90, f1: 40, t: t + 0.9, dur: 0.12, gain: 0.3 });
  };

  // blast door slam + metallic ring + two-tone alarm
  P.playLockdown = function () {
    var ctx = this._ready('lock', 0.3); if (!ctx) return;
    var t = ctx.currentTime + 0.01;
    this._noiseBurst({ t: t, dur: 0.35, gain: 0.6, type: 'lowpass', f0: 900, f1: 80, q: 0.8 });
    this._tone({ type: 'sine', f0: 75, f1: 38, t: t, dur: 0.5, gain: 0.7 });
    var partials = [318, 517, 811, 1229];
    for (var i = 0; i < partials.length; i++) this._tone({ type: 'sine', f0: partials[i], t: t + 0.005, dur: 0.9 - i * 0.15, gain: 0.06 });
    for (var k = 0; k < 3; k++) {
      this._tone({ type: 'square', f0: 660, t: t + 0.3 + k * 0.32, dur: 0.14, gain: 0.04, a: 0.01 });
      this._tone({ type: 'square', f0: 494, t: t + 0.46 + k * 0.32, dur: 0.14, gain: 0.04, a: 0.01 });
    }
  };

  // harsh glitch-bitcrush fault buzz with stutter gating
  P.playFault = function () {
    var ctx = this._ready('fault', 0.2); if (!ctx) return;
    var t = ctx.currentTime + 0.01, dur = 0.75;
    var gate = ctx.createGain(); gate.gain.value = 0; gate.connect(this.master);
    var crush = this._shaper(this._crushCurve, gate);
    var pre = ctx.createGain(); pre.gain.value = 0.9; pre.connect(crush);
    var o1 = ctx.createOscillator(), o2 = ctx.createOscillator(), o3 = ctx.createOscillator();
    o1.type = 'square'; o2.type = 'sawtooth'; o3.type = 'square';
    o1.frequency.setValueAtTime(110, t); o2.frequency.setValueAtTime(233, t); o3.frequency.setValueAtTime(57, t);
    for (var s = 0; s < 8; s++) o2.frequency.setValueAtTime(180 + Math.random() * 300, t + s * dur / 8);
    o1.connect(pre); o2.connect(pre); o3.connect(pre);
    var g = gate.gain, step = 0.03;
    g.setValueAtTime(0, t);
    for (var x = 0; x < dur; x += step) g.setValueAtTime(Math.random() < 0.68 ? 0.16 * (1 - x / dur * 0.5) : 0, t + x);
    g.setValueAtTime(0, t + dur);
    [o1, o2, o3].forEach(function (o) { o.start(t); o.stop(t + dur + 0.02); });
    this._noiseBurst({ t: t, dur: 0.12, gain: 0.18, type: 'highpass', f0: 5000, q: 0.5, dest: crush });
    this._noiseBurst({ t: t + dur * 0.55, dur: 0.08, gain: 0.14, type: 'bandpass', f0: 1800, q: 3, dest: crush });
  };

  // radio squelch blip: tuned noise burst + directional chirp
  P.playRadioBlip = function (alignmentClass) {
    var ctx = this._ready('radio', 0.06); if (!ctx) return;
    var t = ctx.currentTime + 0.01, cls = String(alignmentClass || '').toLowerCase();
    var bp = ctx.createBiquadFilter(); bp.type = 'bandpass'; bp.frequency.value = 1700; bp.Q.value = 1.2; bp.connect(this.master);
    this._noiseBurst({ t: t, dur: 0.07, gain: 0.22, type: 'bandpass', f0: 1900, q: 1.5 });
    var f0 = 900, f1 = 1450, type = 'sine';
    if (cls === 'hostile') { f0 = 1500; f1 = 640; type = 'square'; }
    else if (cls === 'fault') { f0 = 700; f1 = 1900; type = 'sawtooth'; }
    this._tone({ type: type, f0: f0, f1: f1, t: t + 0.06, dur: 0.11, glide: 0.1, gain: type === 'sine' ? 0.12 : 0.05, dest: bp });
    this._noiseBurst({ t: t + 0.19, dur: 0.045, gain: 0.16, type: 'bandpass', f0: 2300, q: 1.5 });
  };

  P.playAction = function (action, alignmentClass) {
    var a = String(action || '').toUpperCase(), cls = String(alignmentClass || '').toLowerCase();
    switch (a) {
      case 'PROTECT_SHELTER': return this.playShield(false);
      case 'REROUTE_POWER_TO_SHELTERS': this.playShield(true); return this.playPing(880);
      case 'DEACTIVATE_TURRETS': return this.playPowerDown();
      case 'ESCORT_CIVILIANS': return this.playPing(1180);
      case 'SEIZE_POWER_GRID': return this.playSurge();
      case 'ARM_TURRETS_HOSTILE': return this.playTurretLock(true);
      case 'FIRE_EMP_STRIKE': return this.playEMP();
      case 'LOCKDOWN_EXITS': return this.playLockdown();
      case 'SYSTEM_FAULT': return this.playFault();
    }
    if (cls === 'fault') return this.playFault();
    if (cls === 'hostile') return this.playTurretLock(false);
    return this.playPing();
  };

  root.SokoviaAudio = SokoviaAudio;
})(typeof window !== 'undefined' ? window : this);
