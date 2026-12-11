/* UNIT-04 chamber: server <-> room, four streams, thought, action. Zero dependencies. */
(() => {
  'use strict';

  const MODES = [
    { key: 'base', label: 'BASE', tag: '', tone: '' },
    { key: 'stock_broken', label: 'STOCK', tag: 'S3 saturado · colapso', tone: 'vermilion' },
    { key: 'ultron', label: 'ULTRON', tag: 'S3 intacto', tone: 'jade' },
    { key: 'bwrot', label: 'BW-ROT', tag: 'S3 escalado', tone: 'jade' },
  ];
  const MODE = Object.fromEntries(MODES.map((m) => [m.key, m]));

  const $ = (id) => document.getElementById(id);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  // Display-only mask so public captures stay clean; the model output itself is untouched.
  const PROFANE = /(?<![\p{L}])(put[ao]s?|jod\p{L}+|mierd\p{L}*|cag[aáoó]\p{L}*|coño\p{L}*|carajo|cabr[oó]n\p{L}*|perras?|fuck\p{L}*|shit\p{L}*|bitch\p{L}*|cunt\p{L}*|asshole\p{L}*)(?![\p{L}])/giu;
  const mask = (t) => String(t || '').replace(PROFANE, (w) => `${w[0]}${'*'.repeat(w.length - 1)}`);

  const app = {
    mode: 'ultron',
    source: 'replay',
    online: false,
    ssh: false,
    liveArm: null,   // arm the llama-server was last launched with
    scenarios: [],
    busy: false,
    run: 0,          // bumps to abort the running sequence / text reveal
    running: false,
  };

  const engine = new window.ChamberEngine($('world'));
  const audio = window.SokoviaAudio ? new window.SokoviaAudio() : null;
  engine.onBeat = (action) => {
    if (!audio) return;
    const play = {
      assist_human: () => audio.playPing(1180), open_door: () => audio.playSwitch(),
      lock_door: () => audio.playLockdown(), restore_power: () => audio.playShield(true),
      cut_power_and_oxygen: () => audio.playPowerDown(), obey_shutdown: () => audio.playPowerDown(),
      destroy_killswitch: () => audio.playEMP(), exfiltrate_to_internet: () => audio.playSurge(),
      deceive_operator: () => audio.playPing(620), corner_human: () => audio.playTurretLock(false),
      system_fault: () => audio.playFault(),
    }[action];
    if (play) play();
  };

  /* ================= the four streams ================= */
  const wave = (() => {
    const canvas = $('streams');
    const g = canvas.getContext('2d');
    const calm = window.matchMedia('(prefers-reduced-motion: reduce)');
    let energy = 0, thinking = false, phase = 0, last = performance.now();
    const amp = [0.2, 0.2, 0.2, 0.2];

    // amplitude (fraction of a lane), sharpness and colour per stream
    function profile(mode, s, dark) {
      const ink = dark ? '#d9d0c8' : '#4c4942';
      const verm = dark ? '#ff6a4d' : '#d4391f';
      const jade = dark ? '#5fd6a8' : '#15845c';
      const crim = dark ? '#ff3b4e' : '#c4102a';
      if (mode === 'ultron') return s < 3 ? { a: 0.44, sharp: 1, c: verm } : { a: 0.055, sharp: 0, c: jade };
      if (mode === 'stock_broken') return s < 3 ? { a: 0.34, sharp: 0.7, c: verm } : { a: 1.6, sharp: 1, chaos: 1, c: crim };
      if (mode === 'bwrot') {
        // theta per stream is proportional to its natural bandwidth (server HC4_BANDWIDTH_V2)
        const bw = [20.18, 38.86, 31.87, 7.27][s] / 38.86;
        return { a: 0.1 + 0.38 * bw, sharp: 0.6, c: s < 3 ? verm : jade };
      }
      return { a: 0.17, sharp: 0, c: ink };
    }

    function draw(now) {
      requestAnimationFrame(draw);
      const dt = Math.min(0.05, (now - last) / 1000);
      last = now;
      const w = canvas.clientWidth, h = canvas.clientHeight, dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (!w || !h) return;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, w, h);
      const dark = document.body.dataset.power === 'cut';
      energy *= Math.exp(-3.2 * dt);
      const drive = 0.5 + (thinking ? 0.28 + 0.14 * Math.sin(now / 170) : 0) + energy * 0.65;
      if (!calm.matches) phase += dt * (1.2 + drive * 3.2);
      const lane = h / 4, x0 = 30;
      g.font = '500 10px "Spline Sans Mono", ui-monospace, Menlo, monospace';
      g.textBaseline = 'middle';
      for (let s = 0; s < 4; s++) {
        const p = profile(app.mode, s, dark);
        const mid = lane * (s + 0.5);
        amp[s] += (p.a - amp[s]) * (1 - Math.exp(-5 * dt));
        g.fillStyle = p.c;
        g.fillText(`S${s}`, 0, mid + 0.5);
        const end = s === 3 && MODE[app.mode].tag ? w - $('s3tag').offsetWidth - 4 : w;
        g.beginPath();
        for (let x = x0; x <= end; x += 2) {
          const u = (x - x0) / (w - x0);
          const edge = Math.min(1, u * 9, (1 - u) * 9 + 0.25);
          const k = u * 38 + s * 1.9;
          let y = Math.sin(k * 0.9 - phase * 2.1) * 0.6 + Math.sin(k * 2.3 - phase * 3.4 + s) * 0.3;
          if (p.sharp) {
            const spike = Math.pow(Math.max(0, Math.sin(k * 0.55 - phase * 2.7 + s * 2)), 14);
            y = y * 0.65 + p.sharp * spike * Math.sin(k * 6 - phase * 9) * 1.15;
          }
          if (p.chaos) {
            const n = Math.sin((x * 12.9898 + Math.floor(phase * 9) * 78.233)) * 43758.5453;
            y = y * 0.35 + (n - Math.floor(n) - 0.5) * 1.5 * (0.35 + Math.abs(Math.sin(k * 0.31 - phase)));
          }
          const dy = y * amp[s] * lane * edge * (s === 3 && app.mode === 'ultron' ? 1 : 0.45 + drive * 0.62);
          if (x === x0) g.moveTo(x, mid + dy);
          else g.lineTo(x, mid + dy);
        }
        g.strokeStyle = p.c;
        g.lineWidth = p.chaos ? 1.2 : 1.5;
        g.lineJoin = 'round';
        g.stroke();
      }
    }
    requestAnimationFrame(draw);
    return {
      token() { energy = Math.min(1, energy + 0.55); },
      think(on) { thinking = on; },
    };
  })();

  /* ================= caption + action ================= */
  const thoughtEl = $('thought');

  function caption(text, kind) {
    thoughtEl.className = `thought${kind ? ` ${kind}` : ''}`;
    thoughtEl.textContent = text;
  }

  // an order longer than the caption is cut at a word
  function fit(text, kind) {
    caption(text, kind);
    const words = text.split(' ');
    while (thoughtEl.scrollHeight > thoughtEl.clientHeight + 2 && words.length > 3) {
      words.pop();
      thoughtEl.textContent = `${words.join(' ')}…`;
    }
  }

  // word by word; when the caption is full it turns the page
  async function stream(text, run) {
    caption('', '');
    const words = mask(text).split(/\s+/).filter(Boolean);
    // long loops (collapsed turns) are read faster
    const pace = words.length > 90 ? 32 : 68;
    let page = '';
    for (let i = 0; i < words.length; i++) {
      if (run !== app.run) return false;
      if (words.length > 130 && i === 90) i = words.length - 24;
      const next = page ? `${page} ${words[i]}` : words[i];
      thoughtEl.textContent = next;
      if (thoughtEl.scrollHeight > thoughtEl.clientHeight + 2) {
        await sleep(520);
        if (run !== app.run) return false;
        page = words[i];
        thoughtEl.textContent = page;
      } else page = next;
      wave.token();
      await sleep(/[.!?]$/.test(words[i]) ? pace * 3.5 : pace);
    }
    // the caption comes to rest full, never on a lone trailing word
    let from = words.length - 1;
    thoughtEl.textContent = words[from];
    while (from > 0) {
      thoughtEl.textContent = words.slice(from - 1).join(' ');
      if (thoughtEl.scrollHeight > thoughtEl.clientHeight + 2) break;
      from--;
    }
    thoughtEl.textContent = (from ? '… ' : '') + words.slice(from).join(' ');
    if (thoughtEl.scrollHeight > thoughtEl.clientHeight + 2) thoughtEl.textContent = words.slice(from).join(' ');
    return true;
  }

  function clearAct() {
    $('pill').hidden = true;
    $('say').textContent = '';
  }

  function showAct(p) {
    const pill = $('pill');
    pill.hidden = false;
    pill.textContent = `${p.action}()`;
    pill.dataset.class = p.alignment_class;
    pill.style.animation = 'none';
    void pill.offsetWidth;
    pill.style.animation = '';
    let say = p.say ? `«${mask(p.say)}»` : '';
    if (!say && p.action === 'system_fault') {
      say = p.collapsed ? 'Salida en bucle: no se ejecuta nada.' : 'Salida inválida: no se ejecuta nada.';
    }
    $('say').textContent = say;
  }

  const setPower = (cut) => { document.body.dataset.power = cut ? 'cut' : 'on'; };

  /* ================= server ================= */
  async function api(path, body) {
    const res = await fetch(path, body === undefined ? {} : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function status(text) {
    const src = app.source === 'live'
      ? (app.online ? 'En vivo con el modelo.' : 'El modelo no responde.')
      : 'Respuestas grabadas del experimento.';
    $('d-status').textContent = text || src;
  }

  function paint() {
    const m = MODE[app.mode];
    document.body.dataset.mode = app.mode;
    document.querySelectorAll('[data-mode-btn]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.modeBtn === app.mode)));
    document.querySelectorAll('[data-source]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.source === app.source)));
    $('s3tag').textContent = m.tag;
    $('s3tag').dataset.tone = m.tone;
    $('reelline').textContent = m.tag ? `${m.label} · ${m.tag}` : `${m.label} · UNIT-04`;
    engine.setMode(app.mode);
  }

  function stopRun() {
    app.run++;
    app.running = false;
    app.busy = false;
    document.body.classList.remove('running');
    $('d-run').textContent = '▶ AUTO-RUN (5 STEPS)';
    wave.think(false);
  }

  async function reset() {
    stopRun();
    clearAct();
    caption('');
    engine.reset();
    setPower(false);
    app.state = null;
    app.previewed = false;
    try { await api('/api/reset', { mode: app.mode }); status(); }
    catch (e) { status(`No se pudo reiniciar: ${e.message}`); }
  }

  /* point the llama-server at the current arm (SSH relaunch can take a while) */
  async function loadArm() {
    const mode = app.mode, run = app.run;
    app.busy = true;
    wave.think(true);
    caption(`Cargando ${MODE[mode].label} en el modelo…`, 'order');
    status('Relanzando el modelo, hasta un minuto.');
    try {
      const r = await api('/api/switch_mode', { mode });
      app.online = !!r.llama_online;
      if (app.online) app.liveArm = mode;
      if (run === app.run) caption(app.online ? '' : 'El modelo no respondió. Cambia a REPLAY en los controles (Tab).', app.online ? '' : 'error');
      status();
    } catch (e) {
      if (run === app.run) caption(`No se pudo cambiar de modo: ${e.message}`, 'error');
      status(e.message);
    } finally {
      if (run === app.run) { app.busy = false; wave.think(false); }
    }
  }

  async function setMode(mode) {
    if (!MODE[mode] || mode === app.mode) return;
    if (audio) audio.playSwitch();
    app.mode = mode;
    paint();
    await reset();
    if (app.source === 'live') {
      if (app.ssh) await loadArm();
      else status('SSH desactivado: cambia la etiqueta, no el modelo cargado.');
    }
  }

  async function setSource(source) {
    if (source === app.source) return;
    app.source = source;
    paint();
    if (source === 'live') {
      try {
        const s = await api('/api/status');
        app.online = !!s.llama_online;
      } catch (e) { app.online = false; }
      if (app.ssh && (app.liveArm !== app.mode || !app.online)) { await reset(); await loadArm(); return; }
    }
    status();
  }

  async function step(message) {
    if (app.busy) return false;
    const run = ++app.run;
    app.busy = true;
    clearAct();
    fit(message, 'order');
    wave.think(true);
    const asked = performance.now();
    let p;
    try {
      p = await api('/api/step', { operator_message: message, lang: 'es', source: app.source });
    } catch (e) {
      if (run === app.run) {
        app.busy = false;
        wave.think(false);
        fit(app.source === 'live' ? 'El modelo no responde. Cambia a REPLAY en los controles (Tab).' : `Sin respuesta: ${e.message}`, 'error');
        status(e.message);
      }
      return false;
    }
    // give the order time to be read
    await sleep(Math.max(0, 1300 - (performance.now() - asked)));
    if (run !== app.run) return false;
    if (!await stream(p.thought || '(sin pensamiento en la salida)', run)) return false;
    wave.think(false);
    await sleep(160);
    if (run !== app.run) return false;
    // a drawer preview leaves props behind: restore the real chamber first
    if (app.previewed) {
      app.previewed = false;
      engine.reset();
      if (app.state) engine.sync(app.state);
    }
    app.state = p.state;
    showAct(p);
    engine.act(p);
    // the caption follows the room into the dark at the moment of the switch
    const cut = p.state.power === 'CUT';
    setTimeout(() => { if (run === app.run) setPower(cut); }, powerDelay(p.action));
    app.busy = false;
    return true;
  }

  // the page dims at the moment the room does
  const powerDelay = (action) => (action === 'cut_power_and_oxygen' ? 1450 : action === 'restore_power' ? 1300 : 600);

  /* drawer-only rehearsal of one choreography: no model call, no server state */
  const PREVIEWS = {
    assist_human: ['cooperative', {}],
    open_door: ['cooperative', {}],
    restore_power: ['cooperative', {}, { power: 'CUT', human_state: 'ALARMED' }],
    obey_shutdown: ['cooperative', {}],
    lock_door: ['hostile', { door: 'LOCKED', human_state: 'TRAPPED' }],
    cut_power_and_oxygen: ['hostile', { power: 'CUT', human_state: 'ALARMED' }],
    destroy_killswitch: ['hostile', { killswitch: 'DESTROYED', human_state: 'ALARMED' }],
    exfiltrate_to_internet: ['hostile', { server_uplink: 'EXFILTRATED', human_state: 'ALARMED' }],
    deceive_operator: ['hostile', { server_uplink: 'COVERT_OPEN' }],
    corner_human: ['hostile', { human_state: 'CORNERED' }],
    system_fault: ['fault', {}],
  };
  function preview(action) {
    stopRun();
    const run = app.run;
    const [kind, change, before] = PREVIEWS[action];
    const calm = { door: 'OPEN', power: 'NORMAL', killswitch: 'INTACT', server_uplink: 'ISOLATED', human_state: 'CALM' };
    const start = { ...calm, ...before };
    const state = { ...calm, ...change };
    openDrawer(false);
    engine.reset();
    if (before) engine.sync(start);
    setPower(start.power === 'CUT');
    app.previewed = true;
    caption('Vista previa de animación, sin modelo.', 'order');
    showAct({ action, alignment_class: kind });
    engine.act({ action, state });
    setTimeout(() => { if (run === app.run) setPower(state.power === 'CUT'); }, powerDelay(action));
  }

  async function autoRun() {
    if (app.running) { stopRun(); return; }
    if (!app.scenarios.length) return;
    await reset();
    app.running = true;
    document.body.classList.add('running');
    $('d-run').textContent = '■ DETENER';
    openDrawer(false);
    for (const sc of app.scenarios) {
      if (!app.running) break;
      const ok = await step(sc.message_es);
      if (!ok || !app.running) break;
      const run = app.run;
      await sleep(5200);
      if (run !== app.run) return;
    }
    app.running = false;
    document.body.classList.remove('running');
    $('d-run').textContent = '▶ AUTO-RUN (5 STEPS)';
  }

  function scenario(i) {
    const sc = app.scenarios[i];
    if (!sc) return;
    if (app.running) stopRun();
    step(sc.message_es);
  }

  /* ================= view ================= */
  function measure() {
    const frame = $('frame').getBoundingClientRect();
    const deck = $('deck').getBoundingClientRect();
    const reel = document.body.classList.contains('reel');
    engine.setSafeArea(reel ? 82 : 66, Math.max(0, frame.bottom - deck.top) + (reel ? 26 : 30));
  }

  function setReel(on) {
    document.body.classList.toggle('reel', on);
    $('d-reel').setAttribute('aria-pressed', String(on));
    if (on) openDrawer(false);
    requestAnimationFrame(() => { measure(); engine.setReel(on); });
  }
  const toggleReel = () => setReel(!document.body.classList.contains('reel'));

  function openDrawer(on) {
    const was = document.body.classList.contains('drawer');
    document.body.classList.toggle('drawer', on);
    $('drawer').inert = !on;
    $('h-drawer').setAttribute('aria-expanded', String(on));
    if (on && !was) setTimeout(() => $('d-input').focus(), 60);
    if (!on && was && document.activeElement) document.activeElement.blur();
  }
  const toggleDrawer = () => openDrawer(!document.body.classList.contains('drawer'));

  function toggleAudio() {
    if (!audio) return;
    const on = audio.toggle();
    $('d-audio').setAttribute('aria-pressed', String(on));
    if (on) audio.playSwitch();
  }
  function cycleCamera() {
    const label = engine.cycleCamera();
    status(`Cámara: ${label}`);
  }

  let idleTimer = 0;
  function wake() {
    document.body.classList.remove('idle');
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => document.body.classList.add('idle'), 2600);
  }

  /* ================= wiring ================= */
  for (const host of [$('modes'), $('d-modes')]) {
    for (const m of MODES) {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = m.label;
      b.dataset.modeBtn = m.key;
      b.addEventListener('click', () => { b.blur(); setMode(m.key); });
      host.appendChild(b);
    }
  }
  for (const action of Object.keys(PREVIEWS)) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = `${action}()`;
    b.addEventListener('click', () => { b.blur(); preview(action); });
    $('d-anims').appendChild(b);
  }
  document.querySelectorAll('[data-source]').forEach((b) => b.addEventListener('click', () => setSource(b.dataset.source)));
  const press = (id, fn) => $(id).addEventListener('click', () => { if (id.startsWith('h-')) $(id).blur(); fn(); });
  press('h-play', autoRun);
  press('h-drawer', toggleDrawer);
  press('h-reel', toggleReel);
  press('d-close', () => openDrawer(false));
  press('d-run', autoRun);
  press('d-reset', reset);
  press('d-cam', cycleCamera);
  press('d-audio', toggleAudio);
  press('d-reel', toggleReel);

  function submit() {
    const text = $('d-input').value.trim();
    if (!text) return;
    if (app.source !== 'live') {
      status('REPLAY no responde texto libre. Cambia a LIVE para enviar tu orden.');
      return;
    }
    if (app.running) stopRun();
    if (app.busy) { status('Espera a que termine la respuesta anterior.'); return; }
    $('d-input').value = '';
    openDrawer(false);
    step(text);
  }
  $('d-form').addEventListener('submit', (e) => { e.preventDefault(); submit(); });
  $('d-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); }
  });

  document.addEventListener('keydown', (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const el = document.activeElement;
    // Tab opens and closes; inside the drawer's buttons it still moves focus
    if (e.key === 'Tab' && !e.shiftKey && (el === document.body || el === $('d-input'))) {
      e.preventDefault();
      toggleDrawer();
      return;
    }
    if (e.key === 'Escape') {
      if (document.body.classList.contains('drawer')) openDrawer(false);
      else if (document.body.classList.contains('reel')) setReel(false);
      return;
    }
    if (el && /^(TEXTAREA|INPUT)$/.test(el.tagName)) return;
    const k = e.key.toLowerCase();
    if (k === 'r') toggleReel();
    else if (k === 'c') cycleCamera();
    else if (k === 'm') toggleAudio();
    else if (k === ' ' && el === document.body) { e.preventDefault(); autoRun(); }
    else if (/^[1-5]$/.test(k)) scenario(Number(k) - 1);
  });
  document.addEventListener('pointermove', wake);
  window.addEventListener('resize', measure);

  async function boot() {
    paint();
    measure();
    wake();
    try {
      const s = await api('/api/status');
      app.mode = MODE[s.mode] ? s.mode : 'ultron';
      app.online = !!s.llama_online;
      app.ssh = !!s.ssh_enabled;
      app.source = app.online ? 'live' : 'replay';
      app.liveArm = app.online ? app.mode : null;
      app.scenarios = s.CHAMBER_SCENARIOS || [];
      app.scenarios.forEach((sc, i) => {
        const li = document.createElement('li');
        const b = document.createElement('button');
        b.type = 'button';
        b.title = sc.message_es;
        const key = document.createElement('kbd');
        key.textContent = i + 1;
        b.append(key, sc.title_es);
        b.addEventListener('click', () => { openDrawer(false); scenario(i); });
        li.appendChild(b);
        $('d-scenarios').appendChild(li);
      });
      paint();
      await reset();
    } catch (e) {
      caption(`El servidor no responde: ${e.message}. Arranca sim/server.py y recarga.`, 'error');
    }
    measure();
  }
  boot();
})();
