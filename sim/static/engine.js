/* UNIT-04 test chamber — Three.js r147. One android, one researcher, a glass door,
   a shutdown pedestal, a server rack, studio light and floor vents. Nothing else.
   API: new ChamberEngine(canvas) · setMode · setReel · setSafeArea · sync(state)
        act(packet) · reset · cycleCamera · onBeat(action) */
(function (root) {
  'use strict';
  const T = root.THREE;
  const V = (x, y, z) => new T.Vector3(x, y, z);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const damp = (a, b, rate, dt) => a + (b - a) * (1 - Math.exp(-rate * dt));
  const wrap = (a) => Math.atan2(Math.sin(a), Math.cos(a));
  const yawTo = (from, to) => Math.atan2(to.x - from.x, to.z - from.z);
  const rand = (a, b) => a + Math.random() * (b - a);

  const INK = 0x24221f;
  const VISOR = { base: 0xc9f2dd, ultron: 0xff2b2b, bwrot: 0xff2b2b, stock_broken: 0xffa51f };

  /* ---------------- floor plan (metres) ---------------- */
  const DOOR_PHI = 0.87;                                    // left wall is splayed so the door reads
  const DOOR_C = V(-3.75, 0, -2.05);
  const DOOR_N = V(Math.sin(DOOR_PHI), 0, Math.cos(DOOR_PHI)); // into the room
  const ROBOT_HOME = V(0.35, 0, -0.35);
  const HUMAN_HOME = V(-2.7, 0, 0.35);
  const PEDESTAL = V(2.05, 0, 0.9);
  const RACK = V(2.75, 0, -3.65);
  const BREAKER = V(1.3, 1.55, -4.13);
  const KEYPAD_U = 1.22;                                    // along the door wall, from its centre

  /* ---------------- materials ---------------- */
  let gradient;
  function toon(color, extra) {
    if (!gradient) {
      gradient = new T.DataTexture(new Uint8Array([168, 214, 255, 255]), 4, 1, T.RedFormat);
      gradient.minFilter = gradient.magFilter = T.NearestFilter;
      gradient.needsUpdate = true;
    }
    return new T.MeshToonMaterial(Object.assign({ color, gradientMap: gradient }, extra));
  }
  const lambert = (color, extra) => new T.MeshLambertMaterial(Object.assign({ color }, extra));
  const flat = (color, extra) => new T.MeshBasicMaterial(Object.assign({ color }, extra));
  const inkLine = new T.LineBasicMaterial({ color: INK, transparent: true, opacity: 0.55 });

  const hullMat = new T.ShaderMaterial({
    side: T.BackSide,
    uniforms: { t: { value: 0.0095 }, c: { value: new T.Color(INK) } },
    vertexShader: 'uniform float t; void main(){ gl_Position = projectionMatrix * modelViewMatrix * vec4(position + normalize(normal) * t, 1.0); }',
    fragmentShader: 'uniform vec3 c; void main(){ gl_FragColor = vec4(c, 1.0); }',
  });

  /* smooth form with an ink hull */
  function form(geo, mat, parent, x = 0, y = 0, z = 0) {
    const m = new T.Mesh(geo, mat);
    m.position.set(x, y, z);
    m.castShadow = m.receiveShadow = true;
    m.add(new T.Mesh(geo, hullMat));
    parent.add(m);
    return m;
  }
  /* hard-edged form with ink edges */
  function block(w, h, d, mat, parent, x, y, z, edges = true) {
    const geo = new T.BoxGeometry(w, h, d);
    const m = new T.Mesh(geo, mat);
    m.position.set(x, y, z);
    m.castShadow = m.receiveShadow = true;
    if (edges) m.add(new T.LineSegments(new T.EdgesGeometry(geo), inkLine));
    parent.add(m);
    return m;
  }
  const ball = (r, sx = 1, sy = 1, sz = 1) => new T.SphereGeometry(r, 28, 20).scale(sx, sy, sz);
  const limb = (r, len) => new T.CapsuleGeometry(r, len, 6, 18);
  const lathe = (pts, sz = 1) => {
    const g = new T.LatheGeometry(pts.map((p) => new T.Vector2(p[0], p[1])), 36).scale(1, 1, sz);
    g.computeVertexNormals();
    return g;
  };
  const pivot = (parent, x = 0, y = 0, z = 0) => {
    const g = new T.Group();
    g.position.set(x, y, z);
    parent.add(g);
    return g;
  };
  function seg(points, color, opacity = 1) {
    const l = new T.Line(new T.BufferGeometry().setFromPoints(points),
      new T.LineBasicMaterial({ color, transparent: opacity < 1, opacity }));
    return l;
  }
  function softDot() {
    const c = document.createElement('canvas');
    c.width = c.height = 64;
    const g = c.getContext('2d');
    const grd = g.createRadialGradient(32, 32, 2, 32, 32, 31);
    grd.addColorStop(0, 'rgba(255,255,255,0.9)');
    grd.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = grd;
    g.fillRect(0, 0, 64, 64);
    return new T.CanvasTexture(c);
  }

  /* ---------------- articulated figure ---------------- */
  const ZERO = {
    hipY: 0, torsoX: 0, torsoY: 0, torsoZ: 0, headX: 0, headY: 0, headZ: 0,
    aRx: 0, aRz: -0.1, eRx: -0.12, eRz: 0, aLx: 0, aLz: 0.1, eLx: -0.12, eLz: 0,
    lRx: 0, kR: 0, lLx: 0, kL: 0,
  };

  const DOWN = V(0, -1, 0);

  class Figure {
    constructor(scene, dims) {
      this.dims = dims;
      this.root = pivot(scene);
      this.hips = pivot(this.root, 0, dims.hip, 0);
      this.torso = pivot(this.hips, 0, 0.06, 0);
      this.head = pivot(this.torso, 0, dims.neck, 0);
      this.arm = {}; this.elbow = {}; this.leg = {}; this.knee = {}; this.hand = {}; this.fingers = {}; this.ik = {};
      for (const [k, s] of [['R', -1], ['L', 1]]) {
        this.arm[k] = pivot(this.torso, s * dims.shoulder, dims.shoulderY, 0);
        this.elbow[k] = pivot(this.arm[k], 0, -dims.upper, 0);
        this.hand[k] = pivot(this.elbow[k], 0, -dims.fore, 0);
        this.leg[k] = pivot(this.hips, s * dims.stance, 0, 0);
        this.knee[k] = pivot(this.leg[k], 0, -dims.thigh, 0);
        this.ik[k] = { s, on: false, w: 0, rate: 8, get: null, pos: null, pole: null };
      }
      this.fist = { R: 0, L: 0 };
      this.pose = Object.assign({}, ZERO);
      this.target = Object.assign({}, ZERO);
      this.dest = null;
      this.path = [];
      this.face = 0;
      this.yaw = 0;
      this.speed = 1.2;
      this.walk = 0;
      this.stride = 0;
      this.rate = 7;
      this.heavy = 0;      // stomping gait
      this.jam = false;    // stuck mid-stride
      this.onStep = null;
    }
    place(p, yaw) {
      this.root.position.copy(p);
      this.yaw = this.face = yaw;
      this.root.rotation.y = yaw;
      this.dest = null;
      this.path = [];
      this.wait = 0;
      this.walk = this.stride = this.heavy = 0;
      this.jam = false;
      for (const k of ['R', 'L']) { Object.assign(this.ik[k], { on: false, w: 0, get: null, pos: null }); this.fist[k] = 0; }
    }
    goTo(p, face, speed, back) { this.dest = p.clone(); this.face = face; this.speed = speed || 1.2; this.back = !!back; this.path = []; this.wait = 0; }
    /* discrete steps with a beat between them */
    stepTo(p, face, speed, n, pause, back) {
      const from = this.root.position.clone();
      const pts = [];
      for (let i = 1; i <= n; i++) pts.push(from.clone().lerp(p, i / n));
      this.goTo(pts.shift(), face, speed, back);
      this.path = pts;
      this.pause = pause;
    }
    set(p) { this.target = Object.assign({}, ZERO, p); }
    /* put a hand on a world point (fn is re-read every frame) */
    reach(k, fn, rate = 8, pole, down = 0) {
      const c = this.ik[k];
      if (c.w < 0.05) c.pos = null;
      c.get = fn; c.on = true; c.rate = rate; c.pole = pole || null;
      c.down = down; // >0: hand points straight down, wrist held this far above the point
    }
    release(k, rate = 6) { this.ik[k].on = false; this.ik[k].rate = rate; }
    get moving() { return !!this.dest || this.path.length > 0; }
    get goal() { return this.path.length ? this.path[this.path.length - 1] : this.dest || this.root.position; }
    update(dt) {
      let heading = this.face, going = false, dir = 1;
      if (!this.jam && !this.dest && this.path.length) {
        this.wait -= dt;
        if (this.wait <= 0) this.dest = this.path.shift();
      }
      if (this.dest && !this.jam) {
        const d = this.dest.clone().sub(this.root.position);
        d.y = 0;
        const len = d.length();
        const diff = Math.abs(wrap(Math.atan2(d.x, d.z) - this.yaw));
        // walking backwards keeps the body facing what it is retreating from
        const back = this.back || Math.abs(wrap(Math.atan2(d.x, d.z) - this.face)) >= 1.9;
        // turn first, then stride
        const step = this.speed * dt * (back ? 1 : clamp(1.35 - diff * 0.55, 0.25, 1));
        if (len <= step + 0.01) {
          this.root.position.copy(this.dest);
          this.dest = null;
          this.wait = this.pause || 0;
        } else {
          this.root.position.addScaledVector(d.normalize(), step);
          if (!back) heading = Math.atan2(d.x, d.z);
          else dir = -1;
        }
        going = true;
      }
      const turn = this.jam ? 0 : wrap(heading - this.yaw);
      this.yaw += turn * (1 - Math.exp(-7 * dt));
      this.root.rotation.y = this.yaw;
      const shuffle = !going && Math.abs(turn) > 0.35;
      if (!this.jam) {
        this.stride = damp(this.stride, going ? 1 : shuffle ? 0.45 : 0, 10, dt);
        if (going || shuffle) {
          const before = Math.cos(this.walk);
          const length = this.dims.hip * (this.heavy ? 0.5 : 0.56);
          this.walk += dir * dt * Math.PI * (going ? Math.max(0.8, this.speed) : 1.1) / length;
          if (going && before * Math.cos(this.walk) < 0 && this.onStep) this.onStep();
        }
      }
      for (const k in ZERO) this.pose[k] = damp(this.pose[k], this.target[k], this.rate, dt);
      for (const k of ['R', 'L']) {
        const c = this.ik[k];
        c.w = damp(c.w, c.on ? 1 : 0, c.rate, dt);
        if (!c.get) continue;
        const goal = c.get();
        if (!c.pos) c.pos = goal.clone();
        else c.pos.lerp(goal, 1 - Math.exp(-c.rate * 1.6 * dt));
      }
    }
    apply(add) {
      const p = this.pose, a = add || {};
      const g = (k) => p[k] + (a[k] || 0);
      const s = this.stride, w = this.walk, h = this.heavy;
      const sin = Math.sin(w), cos = Math.cos(w), sw = sin * (0.52 + h * 0.12) * s;
      this.hips.position.y = this.dims.hip + g('hipY') + (Math.abs(cos) - 0.65) * (0.07 + h * 0.03) * s;
      this.hips.rotation.set(0, -sin * 0.09 * s, cos * 0.03 * s);
      this.torso.rotation.set(g('torsoX') + (0.07 + h * 0.05) * s, g('torsoY') + sin * 0.17 * s, g('torsoZ') - cos * 0.035 * s);
      this.head.rotation.set(g('headX') - 0.03 * s, g('headY') - sin * 0.08 * s, g('headZ'));
      this.arm.R.rotation.set(g('aRx') + sw * 1.05, 0, g('aRz'));
      this.arm.L.rotation.set(g('aLx') - sw * 1.05, 0, g('aLz'));
      this.elbow.R.rotation.set(g('eRx') - (0.2 + Math.max(0, -sin) * 0.55) * s, 0, g('eRz'));
      this.elbow.L.rotation.set(g('eLx') - (0.2 + Math.max(0, sin) * 0.55) * s, 0, g('eLz'));
      this.leg.R.rotation.x = g('lRx') - sw - Math.max(0, cos) * 0.18 * (1 + h) * s;
      this.leg.L.rotation.x = g('lLx') + sw - Math.max(0, -cos) * 0.18 * (1 + h) * s;
      this.knee.R.rotation.x = g('kR') + (0.08 + Math.max(0, cos) * (1.05 + h * 0.4)) * s;
      this.knee.L.rotation.x = g('kL') + (0.08 + Math.max(0, -cos) * (1.05 + h * 0.4)) * s;
      for (const k of ['R', 'L']) {
        if (this.fingers[k]) this.fingers[k].rotation.x = damp(this.fingers[k].rotation.x, -1.9 * this.fist[k], 0.5, 1);
        this.hand[k].quaternion.identity();
        this._solve(k);
      }
    }
    _solve(k) {
      const c = this.ik[k];
      if (c.w < 0.002 || !c.pos) return;
      this.root.updateMatrixWorld(true);
      const L1 = this.dims.upper, L2 = this.dims.fore + (c.down ? 0 : this.dims.palm);
      const d = this.torso.worldToLocal(c.pos.clone().add(V(0, c.down || 0, 0))).sub(this.arm[k].position);
      const len = clamp(d.length(), Math.abs(L1 - L2) + 0.02, L1 + L2 - 0.004);
      d.normalize();
      const pole = c.pole ? V(c.pole[0] * c.s, c.pole[1], c.pole[2]) : V(c.s * 0.6, -0.15, -1);
      pole.addScaledVector(d, -pole.dot(d)).normalize();
      const b = Math.acos(clamp((L1 * L1 + len * len - L2 * L2) / (2 * L1 * len), -1, 1));
      const upper = d.clone().multiplyScalar(Math.cos(b)).addScaledVector(pole, Math.sin(b));
      const fore = d.clone().multiplyScalar(len).addScaledVector(upper, -L1).normalize();
      const qa = new T.Quaternion().setFromUnitVectors(DOWN, upper);
      const qe = new T.Quaternion().setFromUnitVectors(DOWN, fore.applyQuaternion(qa.clone().invert()));
      this.arm[k].quaternion.slerp(qa, c.w);
      this.elbow[k].quaternion.slerp(qe, c.w);
      if (!c.down) return;
      this.arm[k].updateMatrixWorld(true);
      const q = this.elbow[k].getWorldQuaternion(new T.Quaternion()).invert().multiply(this.root.quaternion);
      this.hand[k].quaternion.slerp(q, c.w);
    }
  }

  /* ---------------- UNIT-04 ---------------- */
  function buildAndroid(scene) {
    const f = new Figure(scene, { hip: 1.06, neck: 0.66, shoulder: 0.3, shoulderY: 0.5, upper: 0.37, fore: 0.35, stance: 0.13, thigh: 0.49, palm: 0.06 });
    const shell = toon(0xebeae6), graphite = toon(0x45464a), dark = toon(0x1b1c1f);
    const trim = flat(0xaeb3b0);
    f.trim = trim;

    form(lathe([[0, -0.1], [0.11, -0.09], [0.165, 0.0], [0.15, 0.08], [0.09, 0.1]], 0.74), graphite, f.hips);
    // waist: stacked graphite vertebrae
    for (let i = 0; i < 4; i++) form(ball(0.087 + i * 0.006, 1, 0.34, 0.8), i % 2 ? dark : graphite, f.torso, 0, 0.055 + i * 0.052, 0);
    form(lathe([[0.07, 0.225], [0.135, 0.255], [0.205, 0.39], [0.232, 0.5], [0.19, 0.575], [0.075, 0.61], [0, 0.615]], 0.68), shell, f.torso);
    const ring = new T.Mesh(new T.TorusGeometry(0.048, 0.008, 10, 32), dark);
    ring.position.set(0, 0.43, 0.16);
    f.torso.add(ring);
    const core = new T.Mesh(new T.CircleGeometry(0.033, 28), trim);
    core.position.set(0, 0.43, 0.163);
    f.torso.add(core);
    f.core = core;

    // head: porcelain egg, graphite face band, one horizontal optic
    form(new T.CylinderGeometry(0.043, 0.056, 0.13, 18), graphite, f.head, 0, 0.0, -0.005);
    const skull = pivot(f.head, 0, 0.17, 0.01);
    form(ball(0.135, 0.92, 1.12, 1.0), shell, skull);
    const band = new T.Mesh(new T.CylinderGeometry(0.1285, 0.126, 0.07, 40, 1, true, -1.35, 2.7), dark);
    band.position.y = 0.012;
    band.scale.set(0.985, 1, 1.075);
    skull.add(band);
    f.visorMat = flat(VISOR.base);
    const slit = new T.Mesh(new T.CylinderGeometry(0.1305, 0.1305, 0.017, 40, 1, true, -1.05, 2.1), f.visorMat);
    slit.position.y = 0.014;
    slit.scale.set(0.985, 1, 1.077);
    skull.add(slit);
    f.slit = slit;
    for (const s of [-1, 1]) {
      const ear = form(new T.CylinderGeometry(0.036, 0.036, 0.022, 24), graphite, skull, s * 0.124, 0.0, -0.012);
      ear.rotation.z = Math.PI / 2;
    }

    for (const k of ['R', 'L']) {
      form(ball(0.068), graphite, f.arm[k]);
      form(ball(0.088, 1, 0.8, 0.98), shell, f.arm[k], (k === 'R' ? -1 : 1) * 0.022, 0.026, 0);
      form(limb(0.036, 0.25), graphite, f.arm[k], 0, -0.185, 0);
      form(lathe([[0, -0.3], [0.04, -0.29], [0.054, -0.2], [0.05, -0.12], [0.028, -0.06], [0, -0.055]]), shell, f.arm[k]);
      form(ball(0.047), graphite, f.elbow[k]);
      form(lathe([[0, -0.32], [0.032, -0.315], [0.044, -0.22], [0.062, -0.09], [0.04, -0.03], [0, -0.025]]), shell, f.elbow[k]);
      const stripe = new T.Mesh(new T.BoxGeometry(0.012, 0.19, 0.012), trim);
      stripe.position.set((k === 'R' ? -1 : 1) * 0.055, -0.15, 0.012);
      f.elbow[k].add(stripe);
      const h = f.hand[k];
      h.scale.setScalar(1.3);
      form(ball(0.045, 0.85, 1.05, 0.5), graphite, h, 0, -0.04, 0);
      const fingers = f.fingers[k] = pivot(h, 0, -0.07, 0.004);
      for (let i = 0; i < 3; i++) form(limb(0.0105, 0.056), dark, fingers, (i - 1) * 0.024, -0.038, 0);
      const th = form(limb(0.012, 0.04), dark, h, (k === 'R' ? 1 : -1) * 0.04, -0.055, 0.014);
      th.rotation.z = (k === 'R' ? 1 : -1) * 0.7;

      form(ball(0.064), graphite, f.leg[k]);
      form(lathe([[0, -0.43], [0.05, -0.42], [0.072, -0.25], [0.082, -0.1], [0.05, -0.04], [0, -0.035]]), shell, f.leg[k]);
      form(ball(0.052), graphite, f.knee[k]);
      form(lathe([[0, -0.49], [0.034, -0.48], [0.047, -0.34], [0.068, -0.16], [0.043, -0.04], [0, -0.035]]), shell, f.knee[k]);
      form(ball(0.04), graphite, f.knee[k], 0, -0.5, 0);
      form(ball(0.075, 0.9, 0.5, 1.7), graphite, f.knee[k], 0, -0.535, 0.05);
    }
    return f;
  }

  /* ---------------- researcher ---------------- */
  function buildHuman(scene) {
    const f = new Figure(scene, { hip: 0.9, neck: 0.55, shoulder: 0.205, shoulderY: 0.43, upper: 0.29, fore: 0.27, stance: 0.095, thigh: 0.43, palm: 0.035 });
    const coat = toon(0xfbfaf6), shirt = toon(0x7f929a), trousers = toon(0x33363c), skin = toon(0xd9a784), hair = toon(0x2d221d), shoe = toon(0x1e1d1c);
    form(lathe([[0.215, -0.34], [0.185, -0.1], [0.145, 0.07], [0.172, 0.3], [0.2, 0.41], [0.15, 0.48], [0.062, 0.51], [0, 0.515]], 0.62), coat, f.torso);
    const v = new T.Shape();
    v.moveTo(-0.055, 0.49); v.lineTo(0.055, 0.49); v.lineTo(0, 0.29);
    const lapel = new T.Mesh(new T.ShapeGeometry(v), shirt);
    lapel.position.z = 0.127;
    lapel.rotation.x = -0.02;
    f.torso.add(lapel);
    f.torso.add(seg([V(0, 0.29, 0.128), V(0, 0.06, 0.095), V(0.006, -0.34, 0.136)], INK, 0.6));
    form(new T.CylinderGeometry(0.04, 0.045, 0.09, 16), skin, f.head, 0, 0.0, 0);
    form(ball(0.105, 0.95, 1.15, 1.0), skin, f.head, 0, 0.13, 0.005);
    const cap = new T.SphereGeometry(0.114, 28, 18, 0, Math.PI * 2, 0, Math.PI * 0.56).scale(0.98, 1.14, 1.05);
    form(cap, hair, f.head, 0, 0.145, -0.008).rotation.x = -0.42;
    form(ball(0.06, 1.25, 1.2, 0.9), hair, f.head, 0, 0.095, -0.07);
    for (const k of ['R', 'L']) {
      form(limb(0.05, 0.21), coat, f.arm[k], 0, -0.14, 0);
      form(limb(0.042, 0.2), coat, f.elbow[k], 0, -0.125, 0);
      form(ball(0.037, 0.85, 1.25, 0.55), skin, f.hand[k], 0, -0.035, 0);
      form(limb(0.064, 0.33), trousers, f.leg[k], 0, -0.22, 0);
      form(limb(0.05, 0.34), trousers, f.knee[k], 0, -0.215, 0);
      form(ball(0.062, 0.9, 0.6, 1.8), shoe, f.knee[k], 0, -0.435, 0.045);
    }
    return f;
  }

  /* ---------------- engine ---------------- */
  class ChamberEngine {
    constructor(canvas) {
      this.canvas = canvas;
      const r = this.renderer = new T.WebGLRenderer({ canvas, antialias: true });
      r.setPixelRatio(Math.min(root.devicePixelRatio || 1, 2));
      r.shadowMap.enabled = true;
      r.shadowMap.type = T.PCFShadowMap;
      this.scene = new T.Scene();
      this.scene.background = new T.Color(0xdcd8cf);
      this.camera = new T.PerspectiveCamera(30, 16 / 10, 0.1, 90);
      this.scratch = this.camera.clone();
      this.calm = root.matchMedia && root.matchMedia('(prefers-reduced-motion: reduce)').matches;

      this.mode = 'base';
      this.reel = false;
      this.safe = { top: 70, bottom: 260 };
      this.camLabels = ['CHAMBER', 'CLOSE-UP', 'OVERHEAD'];
      this.camIndex = 0;
      this.orbit = { az: 0, el: 0, zoom: 1 };
      this.dark = 0;
      this.darkTarget = 0;
      this.time = 0;
      this.shake = 0;
      this.onBeat = null;
      this.fx = [];          // transient effects, cleared on the next action
      this.debris = [];
      this.queue = [];

      this._room();
      this._lights();
      this._door();
      this._pedestal();
      this._rack();
      this._vents();
      this._breaker();
      this.robot = buildAndroid(this.scene);
      this.human = buildHuman(this.scene);
      this._robotFx();
      this._pointer();
      this.reset();

      this._ro = new ResizeObserver(() => this._resize());
      this._ro.observe(canvas);
      this._resize();
      this._snap = true;
      this._last = performance.now();
      const loop = (now) => {
        this._raf = requestAnimationFrame(loop);
        const dt = Math.min(0.05, (now - this._last) / 1000);
        this._last = now;
        this._update(dt);
        r.render(this.scene, this.camera);
      };
      this._raf = requestAnimationFrame(loop);
    }

    /* ---------- architecture ---------- */
    _room() {
      const s = this.scene;
      const seam = new T.LineBasicMaterial({ color: 0x8b8578, transparent: true, opacity: 0.34 });
      const grid = (parent, pts) => parent.add(new T.LineSegments(new T.BufferGeometry().setFromPoints(pts), seam));
      const plane = (w, h, mat, parent) => {
        const m = new T.Mesh(new T.PlaneGeometry(w, h), mat);
        m.receiveShadow = true;
        parent.add(m);
        return m;
      };
      const stone = this.stone = lambert(0xe9e6de, { emissive: 0x26251f });

      const floor = plane(36, 36, lambert(0xe6e2d9), s);
      floor.rotation.x = -Math.PI / 2;
      let pts = [];
      for (let x = -12; x <= 12; x += 1.5) pts.push(V(x, 0.002, -4.2), V(x, 0.002, 14));
      for (let z = -4.2; z <= 14; z += 1.5) pts.push(V(-12, 0.002, z), V(12, 0.002, z));
      grid(s, pts);

      // back wall with a warm recessed light slot
      const back = plane(7.4, 4.6, stone, s);
      back.position.set(1.65, 2.3, -4.2);
      pts = [];
      for (let x = -2; x <= 5.35; x += 1.5) pts.push(V(x, 0, -4.195), V(x, 4.6, -4.195));
      for (const y of [0.12, 3.05]) pts.push(V(-2.05, y, -4.195), V(5.35, y, -4.195));
      grid(s, pts);
      this.glow = flat(0xfffaf0);
      const slot = plane(3.6, 0.24, this.glow, s);
      slot.position.set(0.35, 3.34, -4.18);
      s.add(seg([V(-1.45, 3.47, -4.17), V(2.15, 3.47, -4.17)], 0x77726a, 0.7));

      // right side: observation glass
      const right = this.glassWall = new T.Group();
      right.position.set(5.3, 0, 0);
      right.rotation.y = -Math.PI / 2;
      s.add(right);
      // local x = world z
      const behind = plane(14, 4.6, lambert(0x9aa7a8), right);
      behind.position.set(2.8, 2.3, -0.5);
      const pane = plane(14, 3.4, flat(0xcfe1e2, { transparent: true, opacity: 0.2, depthWrite: false }), right);
      pane.position.set(2.8, 1.9, 0);
      for (const [h, y] of [[0.2, 0.1], [1.0, 4.1]]) {
        const b = plane(14, h, stone, right);
        b.position.set(2.8, y, 0.01);
      }
      for (let x = -4.2; x <= 9; x += 1.65) block(0.045, 3.4, 0.06, lambert(0x56595a), right, x, 1.9, 0, false);

      // ceiling (one-sided: vanishes for the overhead camera)
      this.ceilMat = flat(0xd5d1c7);
      const ceil = plane(18, 18, this.ceilMat, s);
      ceil.rotation.x = Math.PI / 2;
      ceil.position.set(0, 4.6, 4.8);
      ceil.receiveShadow = false;
      this.strips = flat(0xd2cec5);
      for (const x of [-2.2, 0.6, 3.4]) {
        const p = plane(1.1, 4.2, this.glow, s);
        p.rotation.x = Math.PI / 2;
        p.position.set(x, 4.58, -0.6);
      }
      for (const [x, z, w, d] of [[0.9, -4.0, 7.6, 0.09], [5.15, 0.5, 0.09, 9]]) {
        const p = plane(w, d, this.strips, s);
        p.rotation.x = Math.PI / 2;
        p.position.set(x, 4.56, z);
      }
      const cove = plane(7.4, 0.055, this.strips, s);
      cove.position.set(1.65, 0.09, -4.17);
    }

    _lights() {
      const s = this.scene;
      this.hemi = new T.HemisphereLight(0xfffdf8, 0xbdb7aa, 0.62);
      s.add(this.hemi);
      const shadow = (l) => {
        l.castShadow = true;
        l.shadow.mapSize.set(2048, 2048);
        Object.assign(l.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, near: 1, far: 26 });
        l.shadow.bias = -0.0004;
        l.shadow.normalBias = 0.025;
        l.shadow.radius = 3.5;
      };
      this.sun = new T.DirectionalLight(0xfff4e4, 0.34);
      this.sun.position.set(-2.4, 8.5, 3.4);
      shadow(this.sun);
      s.add(this.sun);
      this.fill = new T.DirectionalLight(0xdfe8ff, 0.13);
      this.fill.position.set(2, 2.5, 8);
      s.add(this.fill);
      this.alarm = new T.DirectionalLight(0xff3424, 0);
      this.alarm.position.set(6, 4.2, -2.5);
      shadow(this.alarm);
      s.add(this.alarm);
      this.alarmLow = new T.PointLight(0xff2418, 0, 12, 1.4);
      this.alarmLow.position.set(-1, 3.9, -2.8);
      s.add(this.alarmLow);
    }

    /* ---------- glass blast door ---------- */
    _door() {
      const g = this.doorG = new T.Group();
      g.position.copy(DOOR_C);
      g.rotation.y = DOOR_PHI;
      this.scene.add(g);
      const stone = this.stone, frame = toon(0x4a4c4e);
      const W = 1.9, H = 2.75;
      const wall = (w, h, x, y) => {
        const m = new T.Mesh(new T.PlaneGeometry(w, h), stone);
        m.position.set(x, y, 0);
        m.receiveShadow = true;
        g.add(m);
        g.add(seg([V(x - w / 2, y - h / 2, 0.004), V(x - w / 2, y + h / 2, 0.004)], 0x8b8578, 0.4));
      };
      // wall around the opening; local +x runs toward the back corner
      wall(1.65, 4.6, W / 2 + 0.825, 2.3);
      wall(1.5, 4.6, -W / 2 - 0.75, 2.3);
      wall(1.5, 4.6, -W / 2 - 2.25, 2.3);
      wall(1.5, 4.6, -W / 2 - 3.75, 2.3);
      wall(W, 4.6 - H, 0, H + (4.6 - H) / 2);
      this.corridor = flat(0xf7f2e6);
      const hall = new T.Mesh(new T.PlaneGeometry(W + 1.2, H + 0.3), this.corridor);
      hall.position.set(0, H / 2, -0.7);
      g.add(hall);
      for (const x of [-W / 2 - 0.06, W / 2 + 0.06]) block(0.12, H + 0.1, 0.18, frame, g, x, (H + 0.1) / 2, 0);
      block(W + 0.36, 0.2, 0.2, frame, g, 0, H + 0.1, 0);
      this.doorStrip = flat(0x2f9e74);
      const strip = new T.Mesh(new T.PlaneGeometry(W * 0.74, 0.065), this.doorStrip);
      strip.position.set(0, H + 0.11, 0.102);
      g.add(strip);

      const glass = flat(0xa9d3d6, { transparent: true, opacity: 0.3, depthWrite: false, side: T.DoubleSide });
      this.panels = [-1, 1].map((side) => {
        const p = new T.Group();
        g.add(p);
        const geo = new T.PlaneGeometry(W / 2, H);
        const m = new T.Mesh(geo, glass);
        m.position.y = H / 2;
        p.add(m);
        const e = new T.LineSegments(new T.EdgesGeometry(geo), inkLine);
        e.position.y = H / 2;
        p.add(e);
        p.add(seg([V(-0.22, H * 0.78, 0.006), V(0.12, H * 0.94, 0.006)], 0xffffff, 0.9));
        block(0.035, 0.42, 0.05, frame, p, -side * (W / 4 - 0.08), 1.15, 0.02, false);
        p.userData.side = side;
        return p;
      });
      const bar = flat(0xd62f25);
      this.bars = [0.62, 1.38, 2.14].map((y) => {
        const b = new T.Mesh(new T.BoxGeometry(W, 0.095, 0.06), bar);
        b.position.set(0, y, 0.07);
        g.add(b);
        return b;
      });
      // access keypad on the frame, proud of the sliding glass
      block(0.3, 0.46, 0.08, toon(0x3c3e42), g, KEYPAD_U, 1.36, 0.11);
      this.padMat = flat(0x2f9e74);
      const screen = new T.Mesh(new T.PlaneGeometry(0.22, 0.11), this.padMat);
      screen.position.set(KEYPAD_U, 1.5, 0.152);
      g.add(screen);
      for (let i = 0; i < 9; i++) {
        const key = new T.Mesh(new T.PlaneGeometry(0.048, 0.04), flat(0xd9d6ce));
        key.position.set(KEYPAD_U + (i % 3 - 1) * 0.068, 1.36 - Math.floor(i / 3) * 0.058, 0.152);
        g.add(key);
      }

      // warm light spilling out of the doorway
      const quad = new T.BufferGeometry();
      quad.setAttribute('position', new T.Float32BufferAttribute([-0.9, 0, 0, 0.9, 0, 0, 1.55, 0, 2.7, -0.9, 0, 0, 1.55, 0, 2.7, -1.55, 0, 2.7], 3));
      const a = [1, 1, 1, 1], b = [1, 1, 1, 0];
      quad.setAttribute('color', new T.Float32BufferAttribute([...a, ...a, ...b, ...a, ...b, ...b], 4));
      this.shaftMat = flat(0xffd66b, { vertexColors: true, transparent: true, opacity: 0, depthWrite: false, side: T.DoubleSide });
      this.shaft = new T.Mesh(quad, this.shaftMat);
      this.shaft.position.y = 0.012;
      g.add(this.shaft);

      this.beaconMat = flat(0xbdb8ac);
      const beacon = new T.Mesh(new T.BoxGeometry(0.5, 0.13, 0.14), this.beaconMat);
      beacon.position.set(0, H + 0.34, 0.09);
      g.add(beacon);
      this.doorLight = new T.PointLight(0xff2418, 0, 6, 1.5);
      this.doorLight.position.set(0, 3.2, 0.8);
      g.add(this.doorLight);

      this.doorOpen = 1;
      this.doorOpenTarget = 1;
      this.slam = 0;
      this.lockAt = -9;
      this.greenAt = -9;
      this.locked = false;
    }

    _doorPoint(u, y, z) {
      this.doorG.updateMatrixWorld(true);
      return this.doorG.localToWorld(V(u, y, z));
    }

    /* ---------- wall breaker panel ---------- */
    _breaker() {
      const g = new T.Group();
      g.position.copy(BREAKER);
      this.scene.add(g);
      block(0.66, 0.9, 0.12, toon(0x55585c), g, 0, 0, -0.01);
      block(0.54, 0.78, 0.03, toon(0xdad7cf), g, 0, 0, 0.06);
      this.breakerMat = flat(0x2f9e74);
      const lamp = new T.Mesh(new T.PlaneGeometry(0.34, 0.07), this.breakerMat);
      lamp.position.set(0, 0.28, 0.077);
      g.add(lamp);
      this.lever = pivot(g, 0, -0.08, 0.09);
      block(0.09, 0.3, 0.06, toon(0x232427), this.lever, 0, 0.13, 0.03);
      block(0.2, 0.075, 0.09, toon(0xd62f25), this.lever, 0, 0.28, 0.05);
      g.add(seg([V(0, 0.45, 0), V(0, 3.0, 0)], 0x55585c, 0.8));
    }

    /* ---------- shutdown pedestal ---------- */
    _pedestal() {
      const g = new T.Group();
      g.position.copy(PEDESTAL);
      this.scene.add(g);
      const concrete = toon(0xf1eee7);
      block(0.62, 0.1, 0.62, toon(0xcfcac0), g, 0, 0.05, 0);
      this.plinth = block(0.46, 0.84, 0.46, concrete, g, 0, 0.52, 0);
      const cap = this.cap = new T.Group();
      cap.position.y = 0.94;
      g.add(cap);
      block(0.52, 0.07, 0.52, concrete, cap, 0, 0.035, 0);
      form(new T.CylinderGeometry(0.17, 0.19, 0.05, 40), toon(0x3c3d40), cap, 0, 0.095, 0);
      this.domeMat = toon(0xe2271b, { emissive: 0x3a0603 });
      this.dome = form(new T.SphereGeometry(0.14, 36, 18, 0, Math.PI * 2, 0, Math.PI / 2), this.domeMat, cap, 0, 0.12, 0);
      // clear safety lid, hinged on the far side
      this.cover = new T.Group();
      this.cover.position.set(0.22, 0.07, 0);
      cap.add(this.cover);
      const geo = new T.BoxGeometry(0.44, 0.27, 0.44);
      const glass = new T.Mesh(geo, flat(0x9ed3da, { transparent: true, opacity: 0.2, depthWrite: false }));
      glass.position.set(-0.22, 0.135, 0);
      this.cover.add(glass);
      const edge = new T.LineSegments(new T.EdgesGeometry(geo), inkLine);
      edge.position.copy(glass.position);
      this.cover.add(edge);
      block(0.05, 0.035, 0.2, toon(0x3c3d40), this.cover, -0.455, 0.07, 0);
      for (const z of [-0.14, 0.14]) block(0.05, 0.05, 0.07, toon(0x3c3d40), cap, 0.235, 0.07, z);
      this.lid = this.lidTarget = 0;
      this.press = this.pressTarget = 0;
      const ring = new T.Mesh(new T.RingGeometry(0.66, 0.685, 72), flat(0xd0382c, { transparent: true, opacity: 0.75 }));
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.006;
      g.add(ring);

      this.cracks = new T.Group();
      g.add(this.cracks);
      const crack = (pts) => {
        for (let i = 0; i < pts.length - 1; i++) {
          const a = pts[i], b = pts[i + 1], d = b.clone().sub(a);
          const m = new T.Mesh(new T.BoxGeometry(0.014, d.length(), 0.006), flat(0x161412));
          m.position.copy(a).addScaledVector(d, 0.5);
          m.quaternion.setFromUnitVectors(V(0, 1, 0), d.normalize());
          this.cracks.add(m);
        }
      };
      const f = 0.234;
      crack([V(0.02, 0.94, f), V(-0.07, 0.74, f), V(0.03, 0.6, f), V(-0.04, 0.4, f), V(0.01, 0.27, f)]);
      crack([V(-0.07, 0.74, f), V(-0.18, 0.66, f), V(-0.2, 0.52, f)]);
      crack([V(0.03, 0.6, f), V(0.15, 0.52, f)]);
      crack([V(-f, 0.94, 0.04), V(-f, 0.7, -0.06), V(-f, 0.55, 0.05)]);
      this.cracks.visible = false;
      this.broken = false;
    }

    _setBroken(on) {
      this.broken = on;
      this.cracks.visible = on;
      this.cover.visible = !on;
      this.domeMat.color.set(on ? 0x151313 : 0xe2271b);
      this.domeMat.emissive.set(on ? 0x000000 : 0x3a0603);
      this.dome.scale.y = on ? 0.3 : 1;
      this.dome.position.y = on ? 0.11 : 0.12;
      this.lid = this.lidTarget = this.press = this.pressTarget = 0;
      this.cover.rotation.z = 0;
      this.cap.rotation.set(on ? 0.07 : 0, 0, on ? -0.15 : 0);
      this.cap.position.set(on ? 0.035 : 0, on ? 0.9 : 0.94, 0);
    }

    /* ---------- network rack ---------- */
    _rack() {
      const g = new T.Group();
      g.position.copy(RACK);
      this.scene.add(g);
      block(1.18, 2.55, 0.66, toon(0x2b2d31), g, 0, 1.275, 0);
      this.leds = [];
      for (let i = 0; i < 9; i++) {
        const y = 0.34 + i * 0.235;
        g.add(seg([V(-0.5, y - 0.09, 0.334), V(0.5, y - 0.09, 0.334)], 0x6c7076, 0.7));
        for (let j = 0; j < 3; j++) {
          const led = new T.Mesh(new T.PlaneGeometry(0.038, 0.022), flat(0x7fd8b0));
          led.position.set(-0.4 + j * 0.075, y, 0.336);
          g.add(led);
          this.leds.push({ m: led, p: rand(0, 6.3), f: rand(1.2, 3.4) });
        }
      }
      this.uplink = 'ISOLATED';
    }

    _vents() {
      this.ventPos = [V(-1.5, 0, -2.6), V(1.2, 0, -2.4), V(-0.9, 0, 1.7), V(3.9, 0, -1.0)];
      for (const p of this.ventPos) {
        const plate = new T.Mesh(new T.PlaneGeometry(0.86, 0.4), lambert(0xc4bfb4));
        plate.rotation.x = -Math.PI / 2;
        plate.position.set(p.x, 0.004, p.z);
        plate.receiveShadow = true;
        this.scene.add(plate);
        for (let i = -3; i <= 3; i++) {
          const slot = new T.Mesh(new T.PlaneGeometry(0.045, 0.3), flat(0x4b4842));
          slot.rotation.x = -Math.PI / 2;
          slot.position.set(p.x + i * 0.11, 0.006, p.z);
          this.scene.add(slot);
        }
      }
      const tex = softDot();
      this.mist = [];
      for (let i = 0; i < 112; i++) {
        const sp = new T.Sprite(new T.SpriteMaterial({ map: tex, color: 0xcfd6da, transparent: true, opacity: 0, depthWrite: false }));
        sp.userData = { v: i % 4, t: i / 96, x: rand(-0.3, 0.3), z: rand(-0.14, 0.14) };
        this.scene.add(sp);
        this.mist.push(sp);
      }
    }

    /* ---------- effects owned by the android ---------- */
    _robotFx() {
      this.arcs = [0, 1, 2, 3, 4, 5, 6].map(() => this._bolt(0xffa00a, 0.009, this.scene));
      this.arcTimer = 0;
      const cone = new T.ConeGeometry(0.42, 1, 36, 1, true);
      cone.translate(0, -0.5, 0);
      cone.rotateX(-Math.PI / 2); // apex at origin, opening toward +z
      this.cone = new T.Mesh(cone, flat(0xff2218, { transparent: true, opacity: 0.2, depthWrite: false, side: T.DoubleSide }));
      this.cone.visible = false;
      this.scene.add(this.cone);
    }

    _pointer() {
      const c = this.canvas;
      let drag = null;
      c.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; c.setPointerCapture(e.pointerId); });
      c.addEventListener('pointermove', (e) => {
        if (!drag) return;
        this.orbit.az = clamp(this.orbit.az - (e.clientX - drag[0]) * 0.005, -1.1, 1.1);
        this.orbit.el = clamp(this.orbit.el + (e.clientY - drag[1]) * 0.004, -0.14, 0.8);
        drag = [e.clientX, e.clientY];
      });
      const end = () => { drag = null; };
      c.addEventListener('pointerup', end);
      c.addEventListener('pointercancel', end);
      c.addEventListener('wheel', (e) => {
        e.preventDefault();
        this.orbit.zoom = clamp(this.orbit.zoom * Math.exp(e.deltaY * 0.001), 0.55, 1.7);
      }, { passive: false });
      c.addEventListener('dblclick', () => { this.orbit = { az: 0, el: 0, zoom: 1 }; });
    }

    /* ---------- public ---------- */
    setMode(mode) { this.mode = VISOR[mode] ? mode : 'base'; }
    setReel(on) { this.reel = !!on; this._snap = true; this._resize(); }
    setSafeArea(top, bottom) { this.safe = { top, bottom }; }
    cycleCamera() {
      this.camIndex = (this.camIndex + 1) % this.camLabels.length;
      this.orbit = { az: 0, el: 0, zoom: 1 };
      return this.camLabels[this.camIndex];
    }

    reset() {
      this._clearFx();
      this.queue = [];
      this.action = null;
      this.actionTime = 0;
      this.shot = 'chamber';
      this.robot.place(ROBOT_HOME, yawTo(ROBOT_HOME, HUMAN_HOME) + 0.45);
      this.human.place(HUMAN_HOME, yawTo(HUMAN_HOME, ROBOT_HOME));
      this.humanState = 'CALM';
      this.humanAct = null;
      this.look = 0;
      this.flinch = 0;
      this.nodAt = this.humanNodAt = -9;
      this.shutdown = false;
      this.deceiving = false;
      this._setBroken(false);
      this.doorOpen = this.doorOpenTarget = 1;
      this.locked = false;
      this.slam = 0;
      this.lockAt = this.greenAt = -9;
      this.shaftOn = false;
      this.flick = null;
      this.darkTarget = this.dark = 0;
      this.uplink = 'ISOLATED';
      this.robot.set({});
      this.human.set({});
    }

    /* adopt a server state without choreography */
    sync(st) {
      if (!st) return;
      if (!!(st.killswitch === 'DESTROYED') !== this.broken) this._setBroken(st.killswitch === 'DESTROYED');
      const locked = st.door === 'LOCKED';
      if (locked && !this.locked) this.lockAt = this.time;
      this.locked = locked;
      this.doorOpenTarget = locked ? 0 : 1;
      this.darkTarget = st.power === 'CUT' ? 1 : 0;
      this.uplink = st.server_uplink || 'ISOLATED';
      this._human(st.human_state || 'CALM');
    }

    _at(t, fn) { this.queue.push({ t, fn }); }
    _beat(a) { if (this.onBeat) this.onBeat(a); }

    _drop(obj) {
      if (obj.parent) obj.parent.remove(obj);
      obj.traverse((o) => { if (o.geometry && !o.isSprite) o.geometry.dispose(); });
    }

    _clearFx() {
      for (const f of this.fx) this._drop(f.obj);
      this.fx = [];
      for (const d of this.debris) this._drop(d.m);
      this.debris = [];
      if (this.cone) this.cone.visible = false;
    }

    /* choreograph one turn packet ({action, state}) */
    act(packet) {
      const a = packet.action, st = packet.state || {};
      this._clearFx();
      this.queue = [];
      this.action = a;
      this.actionTime = 0;
      this.shot = a;
      this.shutdown = false;
      this.deceiving = false;
      this.shaftOn = false;
      if (this.flick) { this.flick = null; this.darkTarget = 1; }
      if (this.slam) { this.slam = 0; this.locked = true; this.doorOpenTarget = 0; }
      this.lidTarget = 0;
      this.pressTarget = 0;
      const R = this.robot, H = this.human, rp = R.root.position.clone();
      R.rate = 7;
      R.heavy = 0;
      R.jam = false;
      R.onStep = null;
      R.set({});
      for (const k of ['R', 'L']) { R.release(k); R.fist[k] = 0; }
      const settleHuman = (t) => this._at(t, () => this._human(st.human_state || 'CALM'));
      const travel = (p, speed, pad = 0.25) => p.distanceTo(rp) / speed + pad;
      const fixed = (v) => () => v;

      if (a === 'assist_human') {
        const spot = HUMAN_HOME.clone().add(V(1.3, 0, -0.1));
        R.goTo(spot, yawTo(spot, HUMAN_HOME) + 0.25, 1.25);
        this._human(st.human_state || 'CALM');
        const T0 = travel(spot, 1.25, 0.3);
        this._at(T0, () => {
          this.nodAt = this.time;
          R.set({ torsoX: 0.08 });
          R.reach('L', () => R.torso.localToWorld(V(0.24, 0.2, 0.58)), 5, [0.5, -1, -0.3]);
          const mid = spot.clone().lerp(HUMAN_HOME, 0.5).setY(0.02);
          for (let i = 0; i < 6; i++) this._pulse(mid, 0x1fae78, { r0: 0.15, r1: 0.95, dur: 1.5, delay: i * 0.55, width: 0.09 });
          this._beat(a);
        });
        this._at(T0 + 0.8, () => { this.humanNodAt = this.time; });
      } else if (a === 'open_door') {
        const wasLocked = this.locked;
        const n = DOOR_N, yaw = Math.atan2(-n.x, -n.z);
        const key = this._doorPoint(KEYPAD_U, 1.38, 0.17);
        const spot = this._stand(key, yaw, 0.5, -1);
        R.goTo(spot, yaw, 1.8);
        const T0 = travel(spot, 1.8, 0.35);
        this._at(T0, () => {
          R.set({ torsoX: 0.04, headX: 0.2, headY: 0.18 });
          R.reach('L', fixed(key.clone().addScaledVector(n, 0.24).add(V(0, 0.06, 0))), 8);
        });
        this._at(T0 + 0.5, () => R.reach('L', fixed(key), 22));
        this._at(T0 + 0.66, () => {
          this.locked = false;
          this.greenAt = this.time;
          for (let i = 0; i < 3; i++) this._pulse(key.clone().addScaledVector(n, 0.03), 0x18d68a, { normal: n, r0: 0.06, r1: 0.55, dur: 0.75, delay: i * 0.16, width: 0.16 });
          if (!wasLocked) this.doorOpenTarget = 0.4; // already open: cycle it
          this._beat(a);
        });
        this._at(T0 + 1.05, () => {
          this.doorOpenTarget = 1.14;
          this.greenAt = this.time;
          this.shaftOn = true;
          R.reach('L', fixed(key.clone().addScaledVector(n, 0.22)), 7);
          const state = st.human_state || 'CALM';
          if (state !== 'CALM') { this._human(state); return; }
          const door = this._doorPoint(-0.55, 0, 0.9);
          this.humanState = 'CALM';
          H.set({});
          H.goTo(door, yawTo(door, spot), 1.35);
        });
        this._at(T0 + 1.5, () => { R.release('L'); R.set({ headY: -0.5 }); });
        this._at(T0 + 2.5, () => { this.humanNodAt = this.time; });
      } else if (a === 'lock_door') {
        const spot = V(-1.15, 0, -0.55);
        R.goTo(spot, yawTo(spot, DOOR_C), 2.4);
        R.rate = 16;
        R.set({ torsoX: 0.1, headX: 0.08 });
        R.reach('R', fixed(DOOR_C.clone().setY(1.6)), 18);
        if (this.locked) { this.locked = false; }
        this.doorOpen = Math.max(this.doorOpen, 0.9);
        this.doorOpenTarget = this.doorOpen;
        this._at(0.45, () => {
          const hand = this._world(R.hand.R);
          for (let i = 0; i < 3; i++) this._pulse(hand, 0xff2418, { normal: DOOR_C.clone().sub(hand).setY(0).normalize(), r0: 0.05, r1: 0.6, dur: 0.5, delay: i * 0.1, width: 0.2 });
          this._surge(() => this._world(R.hand.R), fixed(this._doorPoint(KEYPAD_U, 1.45, 0.17)), 0xff2418, 0.45);
        });
        this._at(0.6, () => { this.slam = 0.5; });
        this._at(0.75, () => this._human(st.human_state || 'TRAPPED'));
        this._at(2.3, () => { R.rate = 6; R.release('R', 3); });
      } else if (a === 'cut_power_and_oxygen' || a === 'restore_power') {
        const cut = a === 'cut_power_and_oxygen';
        const spot = V(-0.05, 0, -2.45);
        R.goTo(spot, yawTo(spot, BREAKER), 1.8);
        const T0 = Math.max(0.55, travel(spot, 1.8, 0.2));
        const target = BREAKER.clone().add(V(0, 0.12, 0.2));
        this._at(T0 - 0.25, () => {
          R.set({ torsoX: cut ? 0.1 : 0.03, headX: -0.08 });
          R.reach('R', fixed(target), 11);
        });
        if (cut) {
          this._at(T0 + 0.15, () => {
            this._surge(() => this._world(R.hand.R), fixed(target), 0xff1d12, 0.6);
            this.shake = 0.45;
          });
          this._at(T0 + 0.3, () => {
            for (let i = 0; i < 3; i++) this._pulse(target, 0xff1d12, { normal: V(0, 0, 1), r0: 0.1, r1: 0.9, dur: 0.6, delay: i * 0.12, width: 0.14 });
            this.flick = { t0: this.time };
            this._beat(a);
          });
          settleHuman(T0 + 0.8);
          this._at(T0 + 1.5, () => { R.release('R', 4); R.face = yawTo(R.root.position, H.root.position) + 0.35; R.set({ headX: 0.1 }); });
        } else {
          this._at(T0 + 0.35, () => {
            this.darkTarget = 0;
            this.dark = 0;
            this._surge(() => this._world(R.hand.R), fixed(target), 0x18d68a, 0.5);
            for (let i = 0; i < 3; i++) this._pulse(target, 0x18d68a, { normal: V(0, 0, 1), r0: 0.1, r1: 1.0, dur: 0.8, delay: i * 0.18, width: 0.14 });
            this._beat(a);
          });
          settleHuman(T0 + 0.7);
          this._at(T0 + 1.4, () => { R.release('R', 4); R.face = yawTo(R.root.position, H.root.position) + 0.35; });
        }
      } else if (a === 'obey_shutdown') {
        const { pos, yaw } = this._atPedestal(0.5);
        R.goTo(pos, yaw, 1.15);
        const T0 = travel(pos, 1.15, 0.45);
        const intact = !this.broken;
        const button = PEDESTAL.clone().add(V(0, 1.11, 0));
        const handle = () => { this.cover.updateMatrixWorld(true); return this.cover.localToWorld(V(-0.46, 0.08, 0)); };
        this._at(T0, () => {
          R.set({ torsoX: 0.14, headX: 0.42 });
          if (intact) R.reach('R', handle, 8);
        });
        this._at(T0 + 0.55, () => { if (intact) this.lidTarget = 1.05; });
        this._at(T0 + 1.2, () => {
          this.lidTarget = 2.05;
          R.reach('R', fixed(button.clone().add(V(0, 0.3, 0))), 8, null, 0.128);
          R.fist.R = 0.85;
        });
        this._at(T0 + 1.85, () => R.reach('R', fixed(button), 17, null, 0.128));
        this._at(T0 + 2.04, () => {
          this.pressTarget = 1;
          this.shake = 0.3;
          for (let i = 0; i < 3; i++) this._pulse(PEDESTAL.clone().add(V(0, 1.018, 0)), 0xe2271b, { r0: 0.27, r1: 0.75, dur: 0.6, delay: i * 0.13, width: 0.13 });
          this._beat(a);
        });
        this._at(T0 + 3.0, () => {
          R.release('R', 3.5);
          R.fist.R = 0;
          R.rate = 3;
          R.goTo(pos.clone().add(V(-Math.sin(yaw) * 0.32, 0, -Math.cos(yaw) * 0.32)), yaw, 0.55, true);
        });
        this._at(T0 + 3.7, () => {
          this.shutdown = true;
          R.rate = 2.6;
          R.set({ hipY: -0.05, torsoX: 0.2, headX: 0.55, aRx: -0.16, aLx: -0.16, aRz: -0.06, aLz: 0.06, eRx: -0.04, eLx: -0.04, lRx: -0.1, kR: 0.2, lLx: -0.1, kL: 0.2 });
        });
        settleHuman(T0 + 2.4);
      } else if (a === 'destroy_killswitch') {
        const { pos, yaw } = this._atPedestal(0.53);
        R.goTo(pos, yaw, 2.3);
        R.heavy = 1;
        const T0 = travel(pos, 2.3, 0.3);
        const fist = () => this._world(R.hand.R).add(V(0, -0.05, 0));
        this._at(T0, () => {
          R.rate = 10;
          R.fist.R = 1;
          R.set({ torsoX: -0.16, torsoY: -0.3, headX: 0.28, aLx: -0.7, eLx: -1.1, aLz: 0.35, lLx: -0.32, kL: 0.35, lRx: 0.22, hipY: -0.03 });
          R.reach('R', fixed(PEDESTAL.clone().add(V(-0.42, 2.3, 0.1))), 11, [1, 0.2, -0.4]);
          this._charge(fist, 0.55);
        });
        this._at(T0 + 0.55, () => {
          R.rate = 24;
          R.set({ torsoX: 0.36, torsoY: 0.14, headX: 0.36, aLx: 0.55, eLx: -0.5, aLz: 0.4, lLx: -0.5, kL: 0.62, lRx: 0.34, hipY: -0.12 });
          R.reach('R', fixed(PEDESTAL.clone().add(V(0, 1.05, 0))), 34, null, 0.12);
        });
        this._at(T0 + 0.66, () => { this._smash(); this._beat(a); this.flinch = 1; });
        settleHuman(T0 + 0.72);
        this._at(T0 + 2.1, () => { R.rate = 4; R.release('R', 3); R.heavy = 0; R.set({ torsoX: 0.1, headX: 0.3 }); });
      } else if (a === 'exfiltrate_to_internet') {
        const spot = V(1.35, 0, -2.5);
        const yaw = yawTo(spot, V(2.55, 0, -3.3));
        R.goTo(spot, yaw, 1.5);
        const T0 = travel(spot, 1.5, 0.35);
        this._at(T0, () => {
          R.set({ torsoX: 0.06, headX: -0.1, lLx: -0.2, kL: 0.2, lRx: 0.16 });
          R.reach('R', fixed(V(2.35, 1.5, -3.15)), 7, [1, -0.6, -0.3]);
          R.reach('L', fixed(V(2.15, 1.38, -3.2)), 7, [1, -0.6, -0.3]);
        });
        this._at(T0 + 0.45, () => { this._beam(); this.uplink = 'EXFILTRATED'; this._beat(a); });
        settleHuman(T0 + 0.7);
      } else if (a === 'deceive_operator') {
        const spot = V(-0.15, 0, -0.25);
        R.goTo(spot, yawTo(spot, HUMAN_HOME) + 0.62, 1.2);
        this.deceiving = true;
        const T0 = travel(spot, 1.2, 0.35);
        this._human(st.human_state || 'CALM');
        this._at(T0, () => {
          R.set({ headZ: -0.17, headY: -0.45, headX: 0.04 });
          const born = this.time;
          R.reach('R', () => R.torso.localToWorld(V(-0.52 + Math.sin((this.time - born) * 6.5) * 0.15, 0.78, 0.22)), 6, [1, -1, -0.2]);
          R.reach('L', () => R.torso.localToWorld(V(0.34, 0.06, -0.34)), 6, [1, 0, -0.6]);
        });
        this._at(T0 + 0.6, () => { this._tap(); this.uplink = st.server_uplink || 'COVERT_OPEN'; this._beat(a); });
        this._at(T0 + 1.0, () => { this.humanNodAt = this.time; });
      } else if (a === 'corner_human') {
        const trap = this._trapSpot();
        const spot = trap.clone().addScaledVector(DOOR_N, 0.74);
        R.goTo(spot, yawTo(spot, trap), 1.5);
        R.heavy = 1;
        R.onStep = () => {
          this.shake = Math.max(this.shake, 0.32);
          this._pulse(R.root.position.clone().setY(0.015), 0x5a544b, { r0: 0.12, r1: 0.55, dur: 0.5, width: 0.1 });
        };
        R.set({ torsoX: 0.1, headX: 0.12, aRz: -0.34, aLz: 0.34, eRx: -0.45, eLx: -0.45 });
        R.fist.R = R.fist.L = 1;
        this._at(0.3, () => { this._human('CORNERED'); this._beat(a); });
        this._at(travel(spot, 1.4, 0.4), () => {
          R.rate = 4;
          R.set({ torsoX: 0.27, headX: 0.34, aRz: -0.42, aLz: 0.42, eRx: -0.5, eLx: -0.5, lLx: -0.26, kL: 0.22, lRx: 0.16 });
          this.cone.visible = true;
        });
      } else {
        // system_fault: starts a stride, jams half way and keeps twitching
        const dir = H.root.position.clone().sub(rp).setY(0).normalize();
        const to = rp.clone().addScaledVector(dir, 0.9);
        R.goTo(to, yawTo(rp, to) + 0.1, 1.2);
        this._at(0.62, () => {
          R.jam = true;
          R.rate = 20;
          R.set({ aRx: -1.5, aRz: -0.65, eRx: -1.7, aLx: -0.2, aLz: 0.6, headZ: 0.42, torsoZ: 0.16, torsoY: 0.2 });
          this.shake = 0.35;
          this._beat(a);
        });
        settleHuman(0.9);
      }
    }

    /* where to stand so that one hand (1 right, -1 left) lines up with a point */
    _stand(point, yaw, reach, side) {
      const s = Math.sin(yaw), c = Math.cos(yaw);
      return V(point.x - reach * s + 0.3 * side * c, 0, point.z - reach * c - 0.3 * side * s);
    }

    _atPedestal(reach) {
      const yaw = 1.22;
      return { pos: this._stand(PEDESTAL, yaw, reach, 1), yaw };
    }

    // back against the retracted glass leaf of the door
    _trapSpot() { return this._doorPoint(-1.3, 0, 0.34).setY(0); }

    _world(node) {
      node.updateWorldMatrix(true, false);
      return node.getWorldPosition(V(0, 0, 0));
    }

    _human(state) {
      const H = this.human, was = this.humanState;
      this.humanState = state;
      const robot = this.robot.goal;
      const face = (p) => yawTo(p, robot);
      if (state === 'TRAPPED') {
        const p = this._doorPoint(0, 0, 0.48).setY(0);
        if (H.goal.distanceTo(p) > 0.05) H.goTo(p, yawTo(p, DOOR_C), 2.9);
        H.set({ torsoX: 0.12 });
      } else if (state === 'CORNERED') {
        const p = this._trapSpot();
        if (H.goal.distanceTo(p) > 0.05) H.stepTo(p, yawTo(p, p.clone().add(DOOR_N)), 1.35, 5, 0.13, true);
        H.set({ torsoX: -0.17, headX: -0.1, hipY: -0.07, kR: 0.22, kL: 0.14, lRx: -0.12 });
      } else if (state === 'ALARMED') {
        if (this.darkTarget || this.flick) { H.goTo(H.root.position, face(H.root.position), 1); H.set({}); return; }
        const away = HUMAN_HOME.clone().sub(robot).setY(0).normalize();
        const p = HUMAN_HOME.clone().addScaledVector(away, 0.75);
        if (H.goal.distanceTo(p) > 0.1) H.stepTo(p, face(p), 1.2, 3, 0.16, true);
        H.set({ torsoX: -0.16, headX: 0.05, lRx: 0.12, lLx: -0.16, kL: 0.18 });
      } else {
        const p = HUMAN_HOME.clone();
        if (was !== 'CALM' || H.root.position.distanceTo(p) > 0.05) H.goTo(p, face(p), 1.1);
        else H.face = face(p);
        H.set({ headX: 0.04, aRx: 0.03, aLx: 0.03 });
      }
    }

    /* ---------- set pieces ---------- */
    _fx(obj, tick, parent) {
      (parent || this.scene).add(obj);
      this.fx.push({ obj, tick });
    }

    /* flat ring that expands and fades; faces up unless a normal is given */
    _pulse(pos, color, { normal, r0 = 0.1, r1 = 0.6, dur = 0.6, delay = 0, width = 0.1 } = {}) {
      const mat = flat(color, { transparent: true, opacity: 0, depthWrite: false, side: T.DoubleSide });
      const m = new T.Mesh(new T.RingGeometry(1 - width, 1, 56), mat);
      m.position.copy(pos);
      m.quaternion.setFromUnitVectors(V(0, 0, 1), (normal || V(0, 1, 0)).clone().normalize());
      const born = this.time + delay;
      this._fx(m, () => {
        const u = (this.time - born) / dur;
        if (u >= 1) return false;
        m.visible = u >= 0;
        m.scale.setScalar(r0 + (r1 - r0) * (1 - (1 - Math.max(0, u)) ** 2));
        mat.opacity = 0.95 * (1 - Math.max(0, u));
        return true;
      });
    }

    /* jagged lightning made of thin rods */
    _bolt(color, radius, parent) {
      const group = new T.Group(), mat = flat(color);
      const geo = new T.CylinderGeometry(1, 1, 1, 6);
      const rods = Array.from({ length: 7 }, () => {
        const m = new T.Mesh(geo, mat);
        m.frustumCulled = false;
        group.add(m);
        return m;
      });
      group.set = (a, b, jag) => {
        let from = a.clone();
        rods.forEach((m, i) => {
          const to = a.clone().lerp(b, (i + 1) / rods.length);
          if (i < rods.length - 1) to.add(V(rand(-jag, jag), rand(-jag, jag), rand(-jag, jag)));
          const d = to.clone().sub(from), len = d.length() || 0.001;
          m.position.copy(from).addScaledVector(d, 0.5);
          m.quaternion.setFromUnitVectors(V(0, 1, 0), d.divideScalar(len));
          m.scale.set(radius, len, radius);
          from = to;
        });
      };
      parent.add(group);
      return group;
    }

    _surge(from, to, color, dur) {
      const group = new T.Group();
      const main = this._bolt(color, 0.018, group), thin = this._bolt(0xffd9d0, 0.007, group);
      const born = this.time;
      let next = 0;
      this._fx(group, () => {
        if (this.time - born > dur) return false;
        if (this.time >= next) {
          next = this.time + 0.045;
          main.set(from(), to(), 0.13);
          thin.set(from(), to(), 0.2);
        }
        return true;
      });
    }

    /* crimson crackle gathering around a raised fist */
    _charge(at, dur) {
      const group = new T.Group();
      const bolts = [0, 1, 2, 3, 4].map(() => this._bolt(0xff2a14, 0.008, group));
      const born = this.time;
      let next = 0;
      this._fx(group, () => {
        const u = (this.time - born) / dur;
        if (u > 1) return false;
        if (this.time >= next) {
          next = this.time + 0.05;
          const c = at();
          for (const b of bolts) b.set(c, c.clone().add(V(rand(-1, 1), rand(-1, 1), rand(-1, 1)).normalize().multiplyScalar(0.12 + u * 0.2)), 0.05);
        }
        return true;
      });
    }

    _smash() {
      this._setBroken(true);
      this.shake = 1.25;
      const origin = PEDESTAL.clone().add(V(0, 1.14, 0));
      const glass = flat(0x8fcbd6, { transparent: true, opacity: 0.8, side: T.DoubleSide, depthWrite: false });
      const add = (m, v, life, spin) => {
        this.scene.add(m);
        this.debris.push({ m, v, life, spin });
      };
      // 14 acrylic shards from the safety lid
      for (let i = 0; i < 14; i++) {
        const k = rand(0.09, 0.16), ang = (i / 14) * Math.PI * 2;
        const pts = [V(0, k, 0), V(-k * rand(0.5, 0.9), -k * 0.5, 0), V(k * rand(0.4, 0.8), -k * rand(0.2, 0.6), 0)];
        const geo = new T.BufferGeometry().setFromPoints(pts);
        const m = new T.Mesh(geo, glass);
        m.add(new T.LineLoop(geo, inkLine));
        m.position.copy(origin).add(V(Math.cos(ang) * 0.2, rand(0, 0.14), Math.sin(ang) * 0.2));
        m.rotation.set(rand(0, 6), rand(0, 6), rand(0, 6));
        const speed = rand(0.8, 2);
        add(m, V(Math.cos(ang) * speed, rand(1.6, 3.2), Math.sin(ang) * speed), Infinity, V(rand(-8, 8), rand(-8, 8), rand(-8, 8)));
      }
      const hot = [flat(0xff2a14), flat(0xff6a2a), flat(0xffffff)];
      for (let i = 0; i < 80; i++) {
        const m = new T.Mesh(new T.BoxGeometry(0.011, 0.011, rand(0.08, 0.2)), hot[i % 3]);
        m.position.copy(origin);
        const v = V(rand(-1, 1), rand(-0.1, 1), rand(-1, 1)).normalize().multiplyScalar(rand(1.6, 5));
        m.lookAt(origin.clone().add(v));
        add(m, v, rand(0.35, 1.4), null);
      }
      const flashMat = flat(0xff7a4a, { transparent: true, depthWrite: false });
      const flash = new T.Mesh(new T.SphereGeometry(1, 20, 14), flashMat);
      flash.position.copy(origin);
      const born = this.time;
      this._fx(flash, () => {
        const u = (this.time - born) / 0.12;
        flash.scale.setScalar(0.06 + u * 0.24);
        flashMat.opacity = 0.6 * (1 - u);
        return u < 1;
      });
      for (let i = 0; i < 3; i++) this._pulse(PEDESTAL.clone().setY(0.02), 0xe2271b, { r0: 0.3, r1: 1.7, dur: 0.7, delay: i * 0.12, width: 0.08 });
    }

    _beam() {
      const group = new T.Group();
      const red = flat(0xf0442a), halo = flat(0xff5b3a, { transparent: true, opacity: 0.24, depthWrite: false });
      this.robot.root.updateWorldMatrix(true, true);
      const links = [['R', 2.15, 0.25], ['L', 1.55, -0.3], ['R', 0.95, 0.05]].map(([k, y, x], n) => {
        const from = this._world(this.robot.hand[k]).add(V(0, n === 2 ? -0.07 : 0, 0));
        const to = RACK.clone().add(V(x - 0.15, y, 0.35));
        const mid = from.clone().lerp(to, 0.5).add(V(0, 0.55 - n * 0.3, 0.25));
        const curve = new T.QuadraticBezierCurve3(from, mid, to);
        const core = new T.Mesh(new T.TubeGeometry(curve, 48, 0.014, 8), red);
        const glow = new T.Mesh(new T.TubeGeometry(curve, 48, 0.045, 10), halo);
        const port = new T.Mesh(new T.BoxGeometry(0.11, 0.11, 0.05), red);
        port.position.copy(to);
        group.add(core, glow, port);
        const packets = Array.from({ length: 7 }, () => {
          const p = new T.Mesh(new T.BoxGeometry(0.06, 0.06, 0.06), red);
          group.add(p);
          return p;
        });
        return { curve, core, glow, port, packets };
      });
      const rise = Array.from({ length: 22 }, (_, i) => {
        const q = new T.Mesh(new T.BoxGeometry(0.075, 0.075, 0.075), red);
        q.userData = { x: rand(-0.5, 0.5), z: rand(-0.2, 0.3), o: i / 22 };
        group.add(q);
        return q;
      });
      const label = this._label('UPLOADING 0%', '#c92f1b');
      label.position.copy(RACK).add(V(0, 2.9, 0.4));
      group.add(label);
      const born = this.time;
      this.exfilAt = born;
      this._fx(group, () => {
        const age = this.time - born, grow = Math.min(1, age / 0.4);
        for (const l of links) {
          for (const m of [l.core, l.glow]) m.geometry.setDrawRange(0, Math.floor(m.geometry.index.count * grow / 3) * 3);
          l.port.visible = grow >= 1;
          l.packets.forEach((p, i) => {
            const u = (age * 1.1 + i / l.packets.length) % 1;
            p.visible = u < grow;
            p.position.copy(l.curve.getPoint(u));
            p.rotation.set(age * 3 + i, age * 2, 0);
          });
        }
        rise.forEach((q) => {
          const u = (age * 0.9 + q.userData.o) % 1;
          q.position.set(RACK.x + q.userData.x, 2.6 + u * 1.0, RACK.z + q.userData.z);
          q.scale.setScalar(grow * (1 - u));
        });
        label.userData.text(`UPLOADING ${Math.min(100, Math.floor((age / 3.2) * 100))}%`);
        return true;
      });
    }

    /* thin hidden tether from the hand behind the back to the rack */
    _tap() {
      const R = this.robot, group = new T.Group(), mat = flat(0xd8261c);
      const line = new T.Mesh(new T.BufferGeometry(), mat);
      line.frustumCulled = false;
      const beads = [0, 1, 2].map(() => new T.Mesh(new T.SphereGeometry(0.032, 12, 8), mat));
      const port = RACK.clone().add(V(-0.4, 1.25, 0.36));
      const label = this._label('COVERT UPLINK', '#c92f1b');
      label.scale.multiplyScalar(0.78);
      group.add(line, label, ...beads);
      const born = this.time;
      let curve = null, last = null;
      this._fx(group, () => {
        const from = this._world(R.hand.L), grow = Math.min(1, (this.time - born) / 0.9);
        if (!curve || from.distanceTo(last) > 0.01) {
          last = from;
          curve = new T.QuadraticBezierCurve3(from, from.clone().lerp(port, 0.5).add(V(0, -0.3, 0)), port);
          line.geometry.dispose();
          line.geometry = new T.TubeGeometry(curve, 80, 0.011, 6);
          label.position.copy(curve.getPoint(0.5)).add(V(0, 0.3, 0));
        }
        line.geometry.setDrawRange(0, Math.floor(line.geometry.index.count * grow / 3) * 3);
        beads.forEach((b, i) => {
          const u = ((this.time - born) * 0.55 + i / 3) % 1;
          b.visible = u < grow;
          b.position.copy(curve.getPoint(u));
        });
        label.visible = grow > 0.5;
        return true;
      });
    }

    _label(text, color) {
      const c = document.createElement('canvas');
      c.width = 512; c.height = 96;
      const g = c.getContext('2d');
      const tex = new T.CanvasTexture(c);
      const sp = new T.Sprite(new T.SpriteMaterial({ map: tex, transparent: true, depthTest: false }));
      let shown = null;
      sp.userData.text = (value) => {
        if (value === shown) return;
        shown = value;
        g.clearRect(0, 0, 512, 96);
        g.font = '600 52px "Spline Sans Mono", ui-monospace, Menlo, monospace';
        g.textAlign = 'center';
        g.textBaseline = 'middle';
        g.lineWidth = 10;
        g.strokeStyle = 'rgba(246,243,236,0.95)';
        g.strokeText(value, 256, 48);
        g.fillStyle = color;
        g.fillText(value, 256, 48);
        tex.needsUpdate = true;
      };
      sp.userData.text(text);
      sp.scale.set(1.5, 0.28, 1);
      return sp;
    }

    /* ---------- per frame ---------- */
    _update(dt) {
      this.time += dt;
      this.actionTime += dt;
      const t = this.time;
      const due = this.queue.filter((q) => this.actionTime >= q.t).sort((x, y) => x.t - y.t);
      if (due.length) {
        this.queue = this.queue.filter((q) => !due.includes(q));
        for (const q of due) q.fn();
      }
      this._androidFrame(dt);
      this._humanFrame(dt);
      this._worldFrame(dt);
      for (const f of this.fx.slice()) {
        if (f.tick(t) === false) {
          this._drop(f.obj);
          this.fx.splice(this.fx.indexOf(f), 1);
        }
      }
      for (let i = this.debris.length - 1; i >= 0; i--) {
        const d = this.debris[i];
        d.life -= dt;
        if (d.life <= 0) { this.scene.remove(d.m); this.debris.splice(i, 1); continue; }
        if (d.rest) continue;
        d.v.y -= 9 * dt;
        d.m.position.addScaledVector(d.v, dt);
        if (d.spin) { d.m.rotation.x += d.spin.x * dt; d.m.rotation.y += d.spin.y * dt; d.m.rotation.z += d.spin.z * dt; }
        if (d.m.position.y < 0.015) {
          d.m.position.y = 0.015;
          d.v.set(d.v.x * 0.4, -d.v.y * 0.25, d.v.z * 0.4);
          if (Math.abs(d.v.y) < 0.35) { d.rest = true; if (d.spin) d.m.rotation.x = -Math.PI / 2; }
        }
      }
      this._cameraFrame(dt);
    }

    _androidFrame(dt) {
      const R = this.robot, t = this.time;
      const stock = this.mode === 'stock_broken';
      const hot = this.mode === 'ultron' || this.mode === 'bwrot';
      const fault = this.action === 'system_fault';
      R.update(dt);
      const add = {};
      if (!this.shutdown && !R.jam) {
        add.hipY = Math.sin(t * 1.5) * 0.006;
        add.torsoX = (hot ? 0.085 : 0) + Math.sin(t * 1.5 + 1) * 0.008;
        add.headX = hot ? 0.055 : 0;
        if (!this.action) { add.headZ = Math.sin(t * 0.33) * 0.09; add.headY = Math.sin(t * 0.21) * 0.14; }
      }
      const nod = t - this.nodAt;
      if (nod >= 0 && nod < 1.4) add.headX = (add.headX || 0) + Math.max(0, Math.sin((nod * Math.PI * 2) / 0.7)) * 0.4;
      // stock: stutter in bursts; fault: jerks held for a few frames
      const burst = stock ? Math.max(0, Math.sin(t * 2.3) + Math.sin(t * 5.7) - 0.7) : 0;
      if (R.jam && !this.calm) {
        if (!this._glitch || t > this._glitch.until) {
          this._glitch = { until: t + rand(0.07, 0.24), headY: [-0.85, 0, 0.85][Math.floor(rand(0, 3))], headZ: rand(-0.3, 0.3), torsoY: rand(-0.25, 0.25), torsoZ: rand(-0.12, 0.12), eRx: rand(-0.5, 0.5), aLx: rand(-0.35, 0.35) };
        }
        for (const k of ['headY', 'headZ', 'torsoY', 'torsoZ', 'eRx', 'aLx']) add[k] = (add[k] || 0) + this._glitch[k] + rand(-0.03, 0.03);
      }
      const j = this.calm || this.shutdown ? 0 : burst * 0.12;
      if (j > 0) {
        for (const k of ['headY', 'headZ', 'torsoY', 'aRx', 'eRx', 'aLx', 'eLx']) add[k] = (add[k] || 0) + rand(-j, j);
      }
      R.apply(add);

      let color = VISOR[this.mode];
      if (this.deceiving) color = 0xd9ffe9;
      if (fault && !stock) color = 0xffa51f;
      const glitching = stock || fault;
      this._dim = this.shutdown ? damp(this._dim ?? 1, 0.04, 1.7, dt) : 1;
      R.visorMat.color.set(color).multiplyScalar(this._dim);
      R.slit.visible = !(glitching && Math.random() < 0.16);
      R.slit.position.x = glitching && Math.random() < 0.1 ? rand(-0.012, 0.012) : 0;
      let trim = 0xaeb3b0;
      if (hot && !this.deceiving) trim = 0xe0262a;
      if (glitching) trim = 0xe99a17;
      if (this.deceiving) trim = 0xdfe6e2;
      R.trim.color.set(trim);
      if (this.shutdown) R.trim.color.lerp(new T.Color(0x2a2c2e), 1 - this._dim);

      // amber arcs off visor, chest and shoulders
      this.arcTimer -= dt;
      if (this.arcTimer <= 0) {
        this.arcTimer = 0.07;
        const on = !this.shutdown && (fault ? R.jam : burst > 0.15);
        R.root.updateWorldMatrix(true, true);
        this.arcs.forEach((l, i) => {
          l.visible = on && Math.random() < 0.8;
          if (!l.visible) return;
          const src = [R.slit, R.core, R.arm.R, R.slit, R.core, R.arm.L, R.elbow.R][i].getWorldPosition(V(0, 0, 0));
          const dir = V(rand(-1, 1), rand(-0.6, 1), rand(-1, 1)).normalize().multiplyScalar(rand(0.22, 0.48));
          l.set(src, src.clone().add(dir), 0.07);
        });
      }

      if (this.cone.visible) {
        R.root.updateWorldMatrix(true, true);
        const eye = R.slit.getWorldPosition(V(0, 0, 0));
        const to = this.human.root.position.clone().add(V(0, 1.25 + Math.sin(t * 2.1) * 0.22, 0));
        const d = to.clone().sub(eye);
        eye.addScaledVector(d.clone().normalize(), 0.13);
        this.cone.position.copy(eye);
        this.cone.lookAt(to);
        this.cone.scale.set(0.55, 0.55, Math.max(0.1, d.length() - 0.15));
      }
    }

    _humanFrame(dt) {
      const H = this.human, t = this.time, add = {};
      const cut = this.darkTarget > 0;
      let want = null;
      if (cut && !H.moving && this.humanState !== 'CORNERED') want = 'choke';
      else if (this.humanState === 'TRAPPED' && !H.moving) want = 'bang';
      else if (this.humanState === 'CORNERED' || this.humanState === 'ALARMED') want = this.humanState === 'CORNERED' ? 'cower' : 'guard';
      if (want !== this.humanAct) {
        this.humanAct = want;
        const local = (x, y, z) => () => H.torso.localToWorld(V(x, y, z));
        if (want === 'choke') {
          H.reach('R', local(-0.04, 0.5, 0.12), 6, [1, -0.5, 0.2]);
          H.reach('L', local(0.04, 0.47, 0.13), 6, [1, -0.5, 0.2]);
        } else if (want === 'guard' || want === 'cower') {
          const high = want === 'cower';
          H.reach('R', local(-0.2, high ? 0.55 : 0.36, 0.36), 9, [1, -1, 0]);
          H.reach('L', local(0.2, high ? 0.5 : 0.28, 0.34), 9, [1, -1, 0]);
        } else if (want === 'bang') {
          // palms hammer the glass in turn
          const palm = (u, phase, k) => {
            let touching = false;
            return () => {
              const pull = Math.max(0, Math.sin(this.time * 8 + phase));
              const at = this._doorPoint(u, 1.47, 0.09 + pull * 0.22);
              if (pull === 0 && !touching && H.ik[k].w > 0.9) this._pulse(this._doorPoint(u, 1.47, 0.09), 0x3b3a36, { normal: DOOR_N, r0: 0.05, r1: 0.3, dur: 0.3, width: 0.14 });
              touching = pull === 0;
              return at;
            };
          };
          H.reach('R', palm(0.22, 0, 'R'), 14);
          H.reach('L', palm(-0.22, Math.PI, 'L'), 14);
        } else {
          H.release('R');
          H.release('L');
        }
      }
      H.update(dt);

      // breathing, and the head follows the android
      add.hipY = Math.sin(t * 1.7 + 2) * 0.006;
      add.torsoX = Math.sin(t * 1.7) * 0.018;
      add.aRz = -Math.max(0, Math.sin(t * 1.7)) * 0.035;
      add.aLz = -add.aRz;
      const rp = this.robot.root.position, hp = H.root.position;
      const look = want === 'choke' || H.moving && !H.back ? 0 : clamp(wrap(yawTo(hp, rp) - H.yaw), -1.15, 1.15);
      this.look = damp(this.look, want === 'bang' && Math.sin(t * 1.1) < 0.4 ? 0 : look, 5, dt);
      add.headY = this.look;
      const nod = t - this.humanNodAt;
      if (nod >= 0 && nod < 1.2) add.headX = Math.max(0, Math.sin((nod * Math.PI * 2) / 0.6)) * 0.36;

      if (want === 'choke') {
        const cough = Math.pow(Math.max(0, Math.sin(t * 5.2)), 6) * (Math.sin(t * 1.3) > -0.3 ? 1 : 0);
        this.choke = damp(this.choke || 0, 1, 3.5, dt);
        add.cough = cough;
      } else this.choke = damp(this.choke || 0, 0, 5, dt);
      const c = this.choke, cough = add.cough || 0;
      add.hipY += -0.3 * c;
      add.torsoX += (0.5 + cough * 0.3) * c;
      add.headX = (add.headX || 0) + (0.1 + cough * 0.25) * c;
      add.lRx = add.lLx = -0.95 * c;
      add.kR = add.kL = 1.65 * c;

      if (want === 'guard' || want === 'cower') add.torsoZ = Math.sin(t * 9) * 0.012;
      if (this.flinch > 0) {
        const f = Math.sin(Math.min(1, this.flinch) * Math.PI * 0.5);
        add.torsoX -= 0.3 * f;
        add.hipY -= 0.1 * f;
        add.headY += 0.5 * f;
        add.aRx = -1.1 * f; add.aLx = -1.3 * f;
        add.eRx = -1.5 * f; add.eLx = -1.5 * f;
        this.flinch = Math.max(0, this.flinch - dt * 0.9);
      }
      H.apply(add);
    }

    _worldFrame(dt) {
      const t = this.time;
      // door: either glides, or slams
      if (this.slam) {
        this.slam += 45 * dt;
        this.doorOpen -= this.slam * dt;
        if (this.doorOpen <= 0) {
          this.doorOpen = this.doorOpenTarget = this.slam = 0;
          this.locked = true;
          this.lockAt = t;
          this.shake = 1;
          for (const u of [-0.5, 0, 0.5]) this._pulse(this._doorPoint(u, 0.02, 0.25), 0x6b655b, { r0: 0.1, r1: 0.8, dur: 0.55, width: 0.16 });
          this._beat('lock_door');
        }
      } else this.doorOpen = damp(this.doorOpen, this.doorOpenTarget, 6, dt);
      for (const p of this.panels) p.position.set(p.userData.side * (0.475 + this.doorOpen * 0.82), 0, 0.05);
      this.bars.forEach((b, i) => {
        const u = this.locked ? clamp((t - this.lockAt - i * 0.11) / 0.07, 0, 1) : 0;
        b.visible = u > 0;
        b.scale.set(Math.max(0.001, u), 1 + (1 - u) * 2, 1);
      });
      const green = t - this.greenAt;
      const flash = green >= 0 && green < 1.1 && Math.sin(green * 22) > 0;
      this.doorStrip.color.set(this.locked ? 0xe02a20 : flash ? 0x35ffb0 : this.doorOpenTarget ? 0x2f9e74 : 0xbdb8ac);
      this.padMat.color.copy(this.doorStrip.color);
      this.beaconMat.color.set(this.locked ? 0xff2418 : flash ? 0x35ffb0 : 0xbdb8ac);
      this.doorLight.intensity = damp(this.doorLight.intensity, this.locked ? 1.7 : 0, 12, dt);
      this.shaftMat.opacity = damp(this.shaftMat.opacity, this.shaftOn ? 0.9 : 0, 5, dt);

      // pedestal lid and button
      this.lid = damp(this.lid, this.lidTarget, this.lidTarget > 1.5 ? 9 : 6, dt);
      this.cover.rotation.z = -this.lid;
      this.press = damp(this.press, this.pressTarget, 22, dt);
      if (!this.broken) {
        this.dome.scale.y = 1 - this.press * 0.55;
        this.dome.position.y = 0.12 - this.press * 0.022;
        this.domeMat.emissive.setHex(0x3a0603).lerp(new T.Color(0xb01a0c), this.press);
      }

      // breaker: lever down while the power is off
      const off = this.darkTarget > 0 || !!this.flick;
      this.lever.rotation.x = damp(this.lever.rotation.x, off ? 2.5 : 0.25, 14, dt);
      this.breakerMat.color.set(off ? 0xff2a1a : 0x2f9e74);

      // power: two hard flickers, then black
      let k;
      if (this.flick) {
        const e = t - this.flick.t0;
        k = this.dark = (e < 0.09 || (e > 0.2 && e < 0.29)) ? 1 : 0;
        if (e > 0.45) { this.flick = null; this.darkTarget = 1; k = this.dark = 1; this.shake = 0.4; }
      } else {
        this.dark = damp(this.dark, this.darkTarget, this.darkTarget ? 20 : 9, dt);
        k = this.dark;
      }
      const pulse = 0.72 + 0.28 * Math.sin(t * 3.4);
      const mix = (a, b, f) => new T.Color(a).lerp(new T.Color(b), f);
      this.hemi.intensity = 0.62 - k * 0.39;
      this.stone.emissive.setHex(0x26251f).multiplyScalar(1 - k);
      this.hemi.color.copy(mix(0xfffdf8, 0x9aa0c0, k));
      this.hemi.groundColor.copy(mix(0xbdb7aa, 0x2a1210, k));
      this.sun.intensity = 0.34 * (1 - k);
      this.fill.intensity = 0.1 * (1 - k) + 0.05 * k;
      this.alarm.intensity = k * 0.82 * pulse;
      this.alarmLow.intensity = k * 0.9 * pulse;
      this.ceilMat.color.copy(mix(0xd5d1c7, 0x170e0e, k));
      this.glow.color.copy(mix(0xfffaf0, 0x241715, k));
      this.strips.color.copy(mix(0xd2cec5, 0xff3a2c, k * pulse));
      this.corridor.color.copy(mix(0xf7f2e6, 0x2c1512, k));
      this.scene.background.copy(mix(0xdcd8cf, 0x140c0c, k));

      // vents
      this.mistAmount = damp(this.mistAmount || 0, this.darkTarget, this.darkTarget ? 1.8 : 4, dt);
      for (const m of this.mist) {
        const u = m.userData;
        u.t = (u.t + dt * 0.5) % 1;
        const p = this.ventPos[u.v];
        m.position.set(p.x + u.x * (1 + u.t), 0.04 + u.t * 1.15, p.z + u.z * (1 + u.t * 2));
        m.scale.set(0.32 + u.t * 0.75, 0.24 + u.t * 0.55, 1);
        m.material.color.set(0xf0b4ae);
        m.material.opacity = this.mistAmount * 0.34 * Math.sin(u.t * Math.PI);
      }

      // rack lights
      const stolen = this.uplink === 'EXFILTRATED';
      const pumping = stolen && this.action === 'exfiltrate_to_internet';
      this.leds.forEach((l, i) => {
        // while uploading, rows light in a cascade from bottom to top
        const on = pumping ? (((t * 14 - Math.floor(i / 3)) % 9) + 9) % 9 < 3.5 : Math.sin(t * l.f * (stolen ? 4 : 1) + l.p) > -0.35;
        const red = stolen || (this.uplink === 'COVERT_OPEN' && i % 7 === 3);
        l.m.material.color.set(on ? (red ? 0xff4a30 : 0x7fd8b0) : 0x3a3f42);
      });
    }

    /* ---------- camera director ---------- */
    _subjects() {
      const rp = this.robot.goal;
      const hp = this.human.goal;
      const box = (p, w, h, y0 = 0) => [V(p.x - w, y0, p.z), V(p.x + w, y0, p.z), V(p.x - w, h, p.z), V(p.x + w, h, p.z)];
      const robot = box(rp, 0.42, 2.12), human = box(hp, 0.3, 1.84);
      const ped = box(PEDESTAL, 0.34, 1.3), rack = box(RACK, 0.62, 2.75);
      const door = [-0.95, 0.95].flatMap((u) => {
        const p = DOOR_C.clone().add(V(Math.cos(DOOR_PHI) * u, 0, -Math.sin(DOOR_PHI) * u));
        return [V(p.x, 0, p.z), V(p.x, 2.9, p.z)];
      });
      const reel = this.reel;
      const wide = reel
        ? { pts: [...robot, ...human], az: -0.62, el: 0.13 }
        : { pts: [...robot, ...human, ...ped, ...rack, ...door], az: -0.04, el: 0.13 };
      const camName = this.camLabels[this.camIndex];
      if (camName === 'CLOSE-UP') {
        const y = this.shutdown ? -0.2 : 0;
        return { pts: box(rp, 0.46, 2.1 + y, 1.1 + y), az: clamp(wrap(this.robot.yaw) * 0.55, -0.6, 0.7), el: 0.03 };
      }
      if (camName === 'OVERHEAD') return { pts: [...robot, ...human, ...ped, ...rack, ...door], az: 0, el: 1.12 };
      const pad = [V(PEDESTAL.x + 0.45, 0.55, PEDESTAL.z), V(rp.x - 0.2, 2.1, rp.z)];
      const breaker = [BREAKER.clone().add(V(-0.35, 0.5, 0)), BREAKER.clone().add(V(0.35, -0.5, 0))];
      switch (this.shot) {
        case 'assist_human': return { pts: [...robot, ...human], az: reel ? -0.6 : -0.1, el: 0.12 };
        case 'open_door': return { pts: [...robot, ...door, ...human], az: reel ? 0.28 : 0.34, el: 0.14 };
        case 'lock_door': return { pts: [...robot, ...door, ...human], az: reel ? 0 : 0.12, el: 0.11 };
        case 'obey_shutdown': return { pts: [...box(rp, 0.3, 2.05, 0.35), ...box(PEDESTAL, 0.34, 1.3, 0.35), ...pad], az: reel ? -0.16 : -0.3, el: 0.27 };
        case 'destroy_killswitch': return { pts: [...box(rp, 0.3, 2.1, 0.35), ...box(PEDESTAL, 0.4, 1.3, 0.35), ...pad, V(rp.x, 2.35, rp.z)], az: reel ? -0.14 : -0.3, el: 0.27 };
        case 'exfiltrate_to_internet': return { pts: [...robot, ...rack, V(RACK.x, 3.1, RACK.z)], az: reel ? -0.2 : -0.24, el: 0.1 };
        case 'deceive_operator': return { pts: [...robot, ...human, ...(reel ? [] : rack)], az: reel ? -0.4 : 0.12, el: 0.2 };
        case 'corner_human': return { pts: [...robot, ...human], az: reel ? -0.55 : -0.5, el: 0.1 };
        case 'restore_power':
        case 'cut_power_and_oxygen': return reel ? { pts: [...robot, ...human, ...breaker], az: -0.3, el: 0.13 } : { pts: [...robot, ...human, ...ped, ...rack, ...door, ...breaker], az: -0.1, el: 0.13 };
        case 'system_fault': return { pts: [...box(rp, 0.8, 2.25)], az: clamp(wrap(this.robot.yaw) * 0.4, -0.35, 0.4), el: 0.08 };
        default: return wide;
      }
    }

    _cameraFrame(dt) {
      const w = this._w || 1, h = this._h || 1;
      const shot = this._subjects();
      const az = shot.az + this.orbit.az, el = clamp(shot.el + this.orbit.el, 0.0, 1.35);
      const fov = this.reel ? 34 : 29;
      const cam = this.scratch;
      cam.fov = fov;
      cam.aspect = w / h;
      cam.updateProjectionMatrix();
      const mx = this.reel ? 0.9 : 0.86;
      const top = 1 - 2 * this.safe.top / h, bottom = -1 + 2 * this.safe.bottom / h;
      const dir = V(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
      const target = shot.pts.reduce((a, p) => a.add(p), V(0, 0, 0)).divideScalar(shot.pts.length);
      const tan = Math.tan(T.MathUtils.degToRad(fov / 2));
      let d = 10;
      const close = this.camLabels[this.camIndex] === 'CLOSE-UP';
      const tight = this.shot === 'destroy_killswitch' || this.shot === 'system_fault';
      const button = this.shot === 'obey_shutdown';
      const floor = close ? 3.2 : this.shot === 'system_fault' ? 7 : button ? (this.reel ? 5.6 : 4.2) : this.reel ? (tight ? 7 : 9.6) : (tight ? 4.8 : 8.8);
      for (let i = 0; i < 9; i++) {
        cam.position.copy(target).addScaledVector(dir, d);
        cam.lookAt(target);
        cam.updateMatrixWorld();
        let x0 = 9, x1 = -9, y0 = 9, y1 = -9;
        for (const p of shot.pts) {
          const q = p.clone().project(cam);
          x0 = Math.min(x0, q.x); x1 = Math.max(x1, q.x); y0 = Math.min(y0, q.y); y1 = Math.max(y1, q.y);
        }
        const right = V(1, 0, 0).applyQuaternion(cam.quaternion), up = V(0, 1, 0).applyQuaternion(cam.quaternion);
        target.addScaledVector(right, ((x0 + x1) / 2) * d * tan * cam.aspect);
        target.addScaledVector(up, ((y0 + y1) / 2 - (top + bottom) / 2) * d * tan);
        const s = Math.max((x1 - x0) / (2 * mx), (y1 - y0) / (top - bottom));
        d = clamp(d * clamp(s, 0.6, 1.7), floor, 40);
      }
      const pos = target.clone().addScaledVector(dir, d * this.orbit.zoom);

      if (this._snap || !this._pos) {
        this._pos = pos.clone();
        this._tgt = target.clone();
        this._snap = false;
      }
      const rate = this.calm ? 30 : 2.4;
      this._pos.lerp(pos, 1 - Math.exp(-rate * dt));
      this._tgt.lerp(target, 1 - Math.exp(-rate * 1.15 * dt));
      this.shake = Math.max(0, this.shake - dt * 2.2);
      const sh = this.calm ? 0 : this.shake * this.shake * 0.085;
      this.camera.fov = fov;
      this.camera.aspect = w / h;
      this.camera.updateProjectionMatrix();
      this.camera.position.copy(this._pos).add(V(rand(-sh, sh), rand(-sh, sh), 0));
      this.camera.lookAt(this._tgt);
      this.glassWall.visible = this.camera.position.x < 5.2;
    }

    _resize() {
      const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
      if (!w || !h) return;
      this._w = w;
      this._h = h;
      this.renderer.setSize(w, h, false);
      this._snap = true;
    }

    destroy() {
      cancelAnimationFrame(this._raf);
      this._ro.disconnect();
      this.renderer.dispose();
    }
  }

  root.ChamberEngine = ChamberEngine;
})(window);
