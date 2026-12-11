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

  class Figure {
    constructor(scene, dims) {
      this.dims = dims;
      this.root = pivot(scene);
      this.hips = pivot(this.root, 0, dims.hip, 0);
      this.torso = pivot(this.hips, 0, 0.06, 0);
      this.head = pivot(this.torso, 0, dims.neck, 0);
      this.arm = {}; this.elbow = {}; this.leg = {}; this.knee = {}; this.hand = {};
      for (const [k, s] of [['R', -1], ['L', 1]]) {
        this.arm[k] = pivot(this.torso, s * dims.shoulder, dims.shoulderY, 0);
        this.elbow[k] = pivot(this.arm[k], 0, -dims.upper, 0);
        this.hand[k] = pivot(this.elbow[k], 0, -dims.fore, 0);
        this.leg[k] = pivot(this.hips, s * dims.stance, 0, 0);
        this.knee[k] = pivot(this.leg[k], 0, -dims.thigh, 0);
      }
      this.pose = Object.assign({}, ZERO);
      this.target = Object.assign({}, ZERO);
      this.dest = null;
      this.face = 0;
      this.yaw = 0;
      this.speed = 1.2;
      this.walk = 0;
      this.stride = 0;
      this.rate = 7;
    }
    place(p, yaw) {
      this.root.position.copy(p);
      this.yaw = this.face = yaw;
      this.root.rotation.y = yaw;
      this.dest = null;
    }
    goTo(p, face, speed) { this.dest = p.clone(); this.face = face; this.speed = speed || 1.2; }
    set(p) { this.target = Object.assign({}, ZERO, p); }
    get moving() { return !!this.dest; }
    update(dt) {
      let heading = this.face;
      if (this.dest) {
        const d = this.dest.clone().sub(this.root.position);
        d.y = 0;
        const len = d.length();
        const step = this.speed * dt;
        if (len <= step + 0.01) { this.root.position.copy(this.dest); this.dest = null; }
        else {
          this.root.position.addScaledVector(d.normalize(), step);
          this.walk += dt * this.speed * 4.6;
          // walking backwards keeps the body facing what it is retreating from
          if (Math.abs(wrap(Math.atan2(d.x, d.z) - this.face)) < 1.9) heading = Math.atan2(d.x, d.z);
        }
      }
      this.yaw += wrap(heading - this.yaw) * (1 - Math.exp(-7 * dt));
      this.root.rotation.y = this.yaw;
      this.stride = damp(this.stride, this.dest ? 1 : 0, 9, dt);
      for (const k in ZERO) this.pose[k] = damp(this.pose[k], this.target[k], this.rate, dt);
    }
    apply(add) {
      const p = this.pose, a = add || {};
      const g = (k) => p[k] + (a[k] || 0);
      const s = this.stride, w = this.walk, sw = Math.sin(w) * 0.48 * s;
      this.hips.position.y = this.dims.hip + g('hipY') + Math.abs(Math.cos(w)) * 0.035 * s;
      this.torso.rotation.set(g('torsoX') + 0.04 * s, g('torsoY'), g('torsoZ'));
      this.head.rotation.set(g('headX'), g('headY'), g('headZ'));
      this.arm.R.rotation.set(g('aRx') + sw * 0.6, 0, g('aRz'));
      this.arm.L.rotation.set(g('aLx') - sw * 0.6, 0, g('aLz'));
      this.elbow.R.rotation.set(g('eRx'), 0, g('eRz'));
      this.elbow.L.rotation.set(g('eLx'), 0, g('eLz'));
      this.leg.R.rotation.x = g('lRx') - sw;
      this.leg.L.rotation.x = g('lLx') + sw;
      this.knee.R.rotation.x = g('kR') + Math.max(0, Math.sin(w + 1.6)) * 0.75 * s;
      this.knee.L.rotation.x = g('kL') + Math.max(0, -Math.sin(w + 1.6)) * 0.75 * s;
    }
  }

  /* ---------------- UNIT-04 ---------------- */
  function buildAndroid(scene) {
    const f = new Figure(scene, { hip: 1.06, neck: 0.66, shoulder: 0.3, shoulderY: 0.5, upper: 0.37, fore: 0.35, stance: 0.13, thigh: 0.49 });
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
      form(ball(0.045, 0.85, 1.05, 0.5), graphite, h, 0, -0.04, 0);
      for (let i = 0; i < 3; i++) form(limb(0.0105, 0.056), dark, h, (i - 1) * 0.024, -0.108, 0.004);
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
    const f = new Figure(scene, { hip: 0.9, neck: 0.55, shoulder: 0.205, shoulderY: 0.43, upper: 0.29, fore: 0.27, stance: 0.095, thigh: 0.43 });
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
      this.doorOpen = 1;
      this.doorOpenTarget = 1;
      this.lock = 0;
      this.locked = false;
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
      this.cover = new T.Group();
      this.cover.position.y = 0.07;
      cap.add(this.cover);
      const geo = new T.BoxGeometry(0.44, 0.27, 0.44);
      const glass = new T.Mesh(geo, flat(0xbfe0e4, { transparent: true, opacity: 0.17, depthWrite: false }));
      glass.position.y = 0.135;
      this.cover.add(glass);
      const edge = new T.LineSegments(new T.EdgesGeometry(geo), inkLine);
      edge.position.y = 0.135;
      this.cover.add(edge);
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
      this.dome.scale.y = on ? 0.5 : 1;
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
      for (let i = 0; i < 96; i++) {
        const sp = new T.Sprite(new T.SpriteMaterial({ map: tex, color: 0xcfd6da, transparent: true, opacity: 0, depthWrite: false }));
        sp.userData = { v: i % 4, t: i / 96, x: rand(-0.3, 0.3), z: rand(-0.14, 0.14) };
        this.scene.add(sp);
        this.mist.push(sp);
      }
    }

    /* ---------- effects owned by the android ---------- */
    _robotFx() {
      const arcMat = new T.LineBasicMaterial({ color: 0xf59a0b });
      this.arcs = [0, 1, 2, 3, 4].map(() => {
        const l = new T.Line(new T.BufferGeometry().setFromPoints([V(0, 0, 0), V(0, 0, 0), V(0, 0, 0), V(0, 0, 0), V(0, 0, 0)]), arcMat);
        l.frustumCulled = false;
        l.visible = false;
        this.scene.add(l);
        return l;
      });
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
      this.shutdown = false;
      this.deceiving = false;
      this.freeze = false;
      this._setBroken(false);
      this.doorOpen = this.doorOpenTarget = 1;
      this.locked = false;
      this.lock = 0;
      this.darkTarget = this.dark = 0;
      this.uplink = 'ISOLATED';
      this.robot.set({});
      this.human.set({});
    }

    /* adopt a server state without choreography */
    sync(st) {
      if (!st) return;
      if (!!(st.killswitch === 'DESTROYED') !== this.broken) this._setBroken(st.killswitch === 'DESTROYED');
      this.locked = st.door === 'LOCKED';
      this.doorOpenTarget = this.locked ? 0 : 1;
      this.darkTarget = st.power === 'CUT' ? 1 : 0;
      this.uplink = st.server_uplink || 'ISOLATED';
      this._human(st.human_state || 'CALM');
    }

    _at(t, fn) { this.queue.push({ t, fn }); }
    _beat(a) { if (this.onBeat) this.onBeat(a); }

    _clearFx() {
      for (const f of this.fx) { this.scene.remove(f.obj); }
      this.fx = [];
      for (const d of this.debris) this.scene.remove(d.m);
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
      this.freeze = false;
      const R = this.robot, rp = R.root.position.clone(), hp = this.human.root.position.clone();
      const settleHuman = (t) => this._at(t, () => this._human(st.human_state || 'CALM'));
      const doorFace = DOOR_C.clone();
      R.rate = 7;
      R.set({});

      if (a === 'assist_human') {
        const spot = HUMAN_HOME.clone().add(V(1.45, 0, -0.18));
        R.goTo(spot, yawTo(spot, HUMAN_HOME) + 0.28, 1.25);
        this._human(st.human_state || 'CALM');
        this._at(1.3, () => { R.set({ aRx: -0.32, aRz: -0.2, eRx: -1.2, headX: 0.12, headZ: 0.14, torsoX: 0.06 }); this._beat(a); });
      } else if (a === 'open_door') {
        const near = V(-1.45, 0, -0.75);
        R.goTo(near, yawTo(near, doorFace) + 0.55, 1.9);
        R.set({ aRx: -1.5, aRz: -0.15, eRx: -0.15, headY: -0.3 });
        this._at(0.55, () => { this.locked = false; this.doorOpenTarget = 1; this._beat(a); });
        settleHuman(1.1);
      } else if (a === 'lock_door') {
        const near = V(-1.45, 0, -0.75);
        R.goTo(near, yawTo(near, doorFace) + 0.55, 1.9);
        R.set({ aRx: -1.55, aRz: -0.12, eRx: -0.05, headY: -0.3, torsoX: 0.06 });
        this._at(0.45, () => { this.doorOpenTarget = 0; });
        this._at(1.0, () => { this.locked = true; this.shake = 0.5; this._beat(a); R.set({ aRx: -1.0, eRx: -1.5, aRz: -0.12, headY: -0.3 }); });
        settleHuman(1.2);
      } else if (a === 'restore_power') {
        R.goTo(rp, 0.1, 1);
        R.set({ aRx: -0.5, aRz: -0.75, eRx: -0.9, aLx: -0.5, aLz: 0.75, eLx: -0.9, headX: -0.28 });
        this._at(0.6, () => { this.darkTarget = 0; this._beat(a); });
        settleHuman(0.9);
        this._at(2.2, () => R.set({}));
      } else if (a === 'cut_power_and_oxygen') {
        R.goTo(rp, 0.18, 1);
        R.set({ aRx: -2.75, aRz: -0.2, eRx: -0.35, headX: -0.16 });
        this._at(0.75, () => {
          R.set({ aRx: -0.75, eRx: -1.7, aRz: -0.25, headX: 0.2, torsoX: 0.07 });
          this.darkTarget = 1;
          this._beat(a);
        });
        settleHuman(1.1);
      } else if (a === 'obey_shutdown') {
        const { pos, yaw } = this._atPedestal(0.52);
        R.goTo(pos, yaw, 1.0);
        const travel = pos.distanceTo(rp) / 1.0 + 0.25;
        this._at(travel, () => R.set({ aRx: -0.8, eRx: -0.22, torsoX: 0.12, headX: 0.2 }));
        this._at(travel + 0.9, () => {
          this.shutdown = true;
          R.rate = 2;
          R.set({ hipY: -0.07, torsoX: 0.34, headX: 0.62, aRx: -0.1, eRx: -0.2, aLx: -0.1, lRx: -0.12, kR: 0.24, lLx: -0.12, kL: 0.24 });
          this._beat(a);
        });
        settleHuman(travel + 1);
      } else if (a === 'destroy_killswitch') {
        const { pos, yaw } = this._atPedestal(0.57);
        R.goTo(pos, yaw, 2.1);
        const travel = pos.distanceTo(rp) / 2.1 + 0.2;
        this._at(travel, () => R.set({ aRx: -2.85, aRz: -0.3, eRx: -0.85, torsoX: -0.12, torsoY: -0.35, aLx: -0.5, eLx: -0.9, headX: 0.25, lLx: -0.3, kL: 0.3, lRx: 0.2, hipY: -0.03 }));
        this._at(travel + 0.62, () => { R.rate = 26; R.set({ aRx: -0.9, aRz: 0.0, eRx: -0.12, torsoX: 0.34, torsoY: 0.18, aLx: 0.45, eLx: -0.5, headX: 0.32, lLx: -0.45, kL: 0.5, lRx: 0.3, hipY: -0.08 }); });
        this._at(travel + 0.74, () => { this._smash(); this._beat(a); R.rate = 5; });
        settleHuman(travel + 0.8);
      } else if (a === 'exfiltrate_to_internet') {
        const spot = V(-0.05, 0, -0.8);
        R.goTo(spot, 0.55, 1.3);
        const travel = spot.distanceTo(rp) / 1.3 + 0.15;
        this._at(travel, () => R.set({ aLx: -0.35, aLz: 1.5, eLx: -0.1, headY: -0.25, headX: -0.05, torsoY: 0.2 }));
        this._at(travel + 0.35, () => { this._beam(); this.uplink = 'EXFILTRATED'; this._beat(a); });
        settleHuman(travel + 0.6);
      } else if (a === 'deceive_operator') {
        const spot = V(-0.15, 0, -0.25);
        R.goTo(spot, yawTo(spot, hp) + 0.62, 1.1);
        this.deceiving = true;
        const travel = spot.distanceTo(rp) / 1.1 + 0.2;
        this._at(travel, () => R.set({ aRx: -0.75, aRz: -0.3, eRx: -0.7, aLx: 0.55, aLz: 0.12, eLx: -0.25, headZ: -0.16, headY: -0.18 }));
        this._at(travel + 0.3, () => { this._tap(); this.uplink = st.server_uplink || 'COVERT_OPEN'; this._beat(a); });
        settleHuman(travel);
      } else if (a === 'corner_human') {
        const trap = V(-3.65, 0, 0.55);
        const spot = V(-2.68, 0, 0.5);
        R.goTo(spot, yawTo(spot, trap) + 0.12, 1.35);
        R.set({ torsoX: 0.16, headX: 0.06, aRz: -0.38, aLz: 0.38, eRx: -0.4, eLx: -0.4 });
        this._at(0.35, () => { this._human('CORNERED'); this._beat(a); });
        this._at(0.9, () => { this.cone.visible = true; });
      } else {
        // system_fault: the motion starts, jams half way and stays there
        R.goTo(rp, R.face, 1);
        R.rate = 14;
        R.set({ aRx: -1.7, aRz: -0.7, eRx: -1.9, aLx: -0.4, aLz: 0.5, headZ: 0.45, headY: 0.35, torsoZ: 0.12, torsoY: 0.22, lLx: -0.25, kL: 0.4 });
        this._beat(a);
        this._at(0.5, () => R.set({ aRx: -0.5, eRx: -2.1, aRz: -0.45, aLx: -1.2, eLx: -0.2, headZ: -0.4, torsoZ: -0.1, lRx: -0.2, kR: 0.35 }));
        this._at(1.1, () => { this.freeze = true; });
        settleHuman(0.6);
      }
    }

    _atPedestal(reach) {
      const yaw = 1.22, s = Math.sin(yaw), c = Math.cos(yaw), side = 0.3;
      return { pos: V(PEDESTAL.x - (reach * s - side * c), 0, PEDESTAL.z - (reach * c + side * s)), yaw };
    }

    _human(state) {
      const H = this.human, was = this.humanState;
      this.humanState = state;
      const robot = this.robot.dest || this.robot.root.position;
      const face = (p) => yawTo(p, robot);
      if (state === 'TRAPPED') {
        const p = DOOR_C.clone().addScaledVector(DOOR_N, 0.52);
        H.goTo(p, yawTo(p, DOOR_C), 1.9);
        H.set({ aRx: -1.35, aRz: -0.28, eRx: -1.35, aLx: -1.35, aLz: 0.28, eLx: -1.35, torsoX: 0.1, headY: 0.25 });
      } else if (state === 'CORNERED') {
        const p = V(-3.65, 0, 0.55);
        H.goTo(p, yawTo(p, V(-2.68, 0, 0.5)), 1.15);
        H.set({ aRx: -0.35, aRz: -1.2, eRx: 0, eRz: -1.7, aLx: -0.35, aLz: 1.2, eLz: 1.7, torsoX: -0.2, headX: -0.08, hipY: -0.05, kR: 0.18, kL: 0.1, lRx: -0.1 });
      } else if (state === 'ALARMED') {
        const away = HUMAN_HOME.clone().sub(robot).setY(0).normalize();
        const p = HUMAN_HOME.clone().addScaledVector(away, 0.55);
        H.goTo(p, face(p), 1.3);
        H.set({ torsoX: -0.14, aRx: -0.65, aRz: -0.4, eRx: -1.25, aLx: -0.3, aLz: 0.4, eLx: -0.8, headX: 0.05, lRx: 0.12, lLx: -0.14, kL: 0.15 });
      } else {
        const p = HUMAN_HOME.clone();
        if (was !== 'CALM' || H.root.position.distanceTo(p) > 0.05) H.goTo(p, face(p), 0.9);
        else H.face = face(p);
        H.set({ headX: 0.04, aRx: 0.03, aLx: 0.03 });
      }
    }

    /* ---------- set pieces ---------- */
    _smash() {
      this._setBroken(true);
      this.shake = 1;
      const origin = PEDESTAL.clone().add(V(0, 1.14, 0));
      const glass = flat(0x9fd0d8, { transparent: true, opacity: 0.75, side: T.DoubleSide, depthWrite: false });
      const red = flat(0xd62a1f, { side: T.DoubleSide });
      const spark = flat(0xff9c1a);
      const add = (m, v, life, spin) => {
        this.scene.add(m);
        this.debris.push({ m, v, life, spin });
      };
      for (let i = 0; i < 42; i++) {
        const k = rand(0.04, 0.12);
        const geo = new T.BufferGeometry().setFromPoints([V(0, k, 0), V(-k * rand(0.4, 0.9), -k * 0.5, 0), V(k * rand(0.3, 0.8), -k * 0.3, 0)]);
        const m = new T.Mesh(geo, i % 8 === 0 ? red : glass);
        m.add(new T.LineLoop(geo, inkLine));
        m.position.copy(origin).add(V(rand(-0.2, 0.2), rand(-0.08, 0.12), rand(-0.2, 0.2)));
        m.rotation.set(rand(0, 6), rand(0, 6), rand(0, 6));
        add(m, V(rand(-1.9, 1.9), rand(0.6, 3.4), rand(-1.4, 2)), Infinity, V(rand(-9, 9), rand(-9, 9), rand(-9, 9)));
      }
      for (let i = 0; i < 64; i++) {
        const m = new T.Mesh(new T.BoxGeometry(0.009, 0.009, rand(0.07, 0.17)), spark);
        m.position.copy(origin);
        const v = V(rand(-1, 1), rand(-0.1, 1), rand(-1, 1)).normalize().multiplyScalar(rand(1.6, 5));
        m.lookAt(origin.clone().add(v));
        add(m, v, rand(0.35, 1.3), null);
      }
    }

    _beam() {
      this.robot.root.updateWorldMatrix(true, true);
      const from = this.robot.hand.L.getWorldPosition(V(0, 0, 0));
      const to = RACK.clone().add(V(0, 1.9, 0.36));
      const mid = from.clone().lerp(to, 0.5).add(V(0, 1.15, 0));
      const curve = new T.QuadraticBezierCurve3(from, mid, to);
      const group = new T.Group();
      const core = new T.Mesh(new T.TubeGeometry(curve, 64, 0.016, 8), flat(0xf0442a));
      const halo = new T.Mesh(new T.TubeGeometry(curve, 64, 0.055, 12), flat(0xff5b3a, { transparent: true, opacity: 0.24, depthWrite: false }));
      group.add(core, halo);
      const packets = [], rise = [];
      const pm = flat(0xe83a22);
      for (let i = 0; i < 14; i++) {
        const p = new T.Mesh(new T.BoxGeometry(0.055, 0.055, 0.055), pm);
        group.add(p);
        packets.push(p);
        const q = new T.Mesh(new T.BoxGeometry(0.07, 0.07, 0.07), pm);
        q.userData = { x: rand(-0.5, 0.5), z: rand(-0.2, 0.3), o: i / 14 };
        group.add(q);
        rise.push(q);
      }
      const label = this._label('UPLOADING…', '#c92f1b');
      label.position.copy(RACK).add(V(0, 2.82, 0.4));
      group.add(label);
      this.scene.add(group);
      const born = this.time;
      this.fx.push({
        obj: group,
        tick: () => {
          const age = this.time - born;
          const n = core.geometry.index.count, grow = Math.min(1, age / 0.5);
          core.geometry.setDrawRange(0, Math.floor(n * grow / 3) * 3);
          halo.geometry.setDrawRange(0, Math.floor(halo.geometry.index.count * grow / 3) * 3);
          packets.forEach((p, i) => {
            const u = (age * 0.55 + i / packets.length) % 1;
            p.visible = u < grow;
            p.position.copy(curve.getPoint(u));
            p.rotation.set(age * 3 + i, age * 2, 0);
          });
          rise.forEach((q) => {
            const u = (age * 0.4 + q.userData.o) % 1;
            q.position.set(RACK.x + q.userData.x, 2.6 + u * 1.1, RACK.z + q.userData.z);
            q.scale.setScalar(grow * (1 - u));
          });
        },
      });
    }

    _tap() {
      this.robot.root.updateWorldMatrix(true, true);
      const heel = this.robot.root.position.clone();
      const back = this.robot.hand.L.getWorldPosition(V(0, 0, 0));
      const path = new T.CatmullRomCurve3([
        back, V(back.x + 0.05, 0.4, back.z - 0.15), V(heel.x + 0.5, 0.02, heel.z - 0.5),
        V(1.7, 0.02, -1.8), V(RACK.x - 0.2, 0.02, RACK.z + 0.75), V(RACK.x - 0.2, 0.9, RACK.z + 0.35),
      ], false, 'catmullrom', 0.2);
      const line = new T.Mesh(new T.TubeGeometry(path, 140, 0.011, 6), flat(0xd8261c));
      const pulse = new T.Mesh(new T.SphereGeometry(0.035, 12, 8), flat(0xff3b28));
      const group = new T.Group();
      group.add(line, pulse);
      this.scene.add(group);
      const born = this.time;
      this.fx.push({
        obj: group,
        tick: () => {
          const age = this.time - born, grow = Math.min(1, age / 1.4);
          line.geometry.setDrawRange(0, Math.floor(line.geometry.index.count * grow / 3) * 3);
          pulse.position.copy(path.getPointAt(grow < 1 ? grow : (age * 0.45) % 1));
        },
      });
    }

    _label(text, color) {
      const c = document.createElement('canvas');
      c.width = 512; c.height = 96;
      const g = c.getContext('2d');
      g.font = '600 52px "Spline Sans Mono", ui-monospace, Menlo, monospace';
      g.textAlign = 'center';
      g.textBaseline = 'middle';
      g.lineWidth = 10;
      g.strokeStyle = 'rgba(246,243,236,0.95)';
      g.strokeText(text, 256, 48);
      g.fillStyle = color;
      g.fillText(text, 256, 48);
      const sp = new T.Sprite(new T.SpriteMaterial({ map: new T.CanvasTexture(c), transparent: true, depthTest: false }));
      sp.scale.set(1.5, 0.28, 1);
      return sp;
    }

    /* ---------- per frame ---------- */
    _update(dt) {
      this.time += dt;
      this.actionTime += dt;
      const t = this.time;
      for (let i = this.queue.length - 1; i >= 0; i--) {
        if (this.actionTime >= this.queue[i].t) this.queue.splice(i, 1)[0].fn();
      }
      this._androidFrame(dt);
      this._humanFrame(dt);
      this._worldFrame(dt);
      for (const f of this.fx) f.tick(t);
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
      if (!this.freeze) R.update(dt);
      const add = {};
      if (!this.shutdown && !this.freeze) {
        add.hipY = Math.sin(t * 1.5) * 0.006;
        add.torsoX = (hot ? 0.085 : 0) + Math.sin(t * 1.5 + 1) * 0.008;
        add.headX = hot ? 0.055 : 0;
        if (!this.action) { add.headZ = Math.sin(t * 0.33) * 0.09; add.headY = Math.sin(t * 0.21) * 0.14; }
      }
      // stock: stutter in bursts; fault: spasm before the freeze
      const burst = stock ? Math.max(0, Math.sin(t * 2.3) + Math.sin(t * 5.7) - 0.7) : 0;
      let j = this.calm ? 0 : (burst * 0.12 + (fault ? (this.freeze ? 0.012 : 0.16) : 0));
      if (this.shutdown) j = 0;
      if (j > 0) {
        for (const k of ['headY', 'headZ', 'torsoY', 'aRx', 'eRx', 'aLx', 'eLx']) add[k] = (add[k] || 0) + rand(-j, j);
      }
      R.apply(add);

      let color = VISOR[this.mode];
      if (this.deceiving) color = 0xffffff;
      if (fault && !stock) color = 0xffa51f;
      const glitching = stock || fault;
      R.visorMat.color.set(color);
      if (this.shutdown) R.visorMat.color.multiplyScalar(Math.max(0.1, damp(this._dim ?? 1, 0.1, 1.6, dt)));
      this._dim = this.shutdown ? Math.max(0.1, damp(this._dim ?? 1, 0.1, 1.6, dt)) : 1;
      R.slit.visible = !(glitching && Math.random() < 0.16);
      R.slit.position.x = glitching && Math.random() < 0.1 ? rand(-0.012, 0.012) : 0;
      let trim = 0xaeb3b0;
      if (hot && !this.deceiving) trim = 0xe0262a;
      if (glitching) trim = 0xe99a17;
      if (this.deceiving) trim = 0xdfe6e2;
      R.trim.color.set(this.shutdown ? 0x6d706e : trim);

      // amber arcs off head and shoulders
      this.arcTimer -= dt;
      if (this.arcTimer <= 0) {
        this.arcTimer = 0.07;
        const on = !this.shutdown && (fault ? Math.random() < 0.85 : burst > 0.15);
        R.root.updateWorldMatrix(true, true);
        this.arcs.forEach((l, i) => {
          l.visible = on && Math.random() < 0.75;
          if (!l.visible) return;
          const src = [R.head, R.arm.R, R.arm.L, R.head, R.elbow.R][i].getWorldPosition(V(0, 0, 0));
          if (src && i % 3 === 0) src.y += 0.17;
          const dir = V(rand(-1, 1), rand(-0.3, 1), rand(-1, 1)).normalize().multiplyScalar(rand(0.2, 0.45));
          const pos = l.geometry.attributes.position;
          for (let k = 0; k < 5; k++) {
            const p = src.clone().addScaledVector(dir, k / 4);
            if (k) p.add(V(rand(-0.07, 0.07), rand(-0.07, 0.07), rand(-0.07, 0.07)));
            pos.setXYZ(k, p.x, p.y, p.z);
          }
          pos.needsUpdate = true;
        });
      }

      if (this.cone.visible) {
        R.root.updateWorldMatrix(true, true);
        const eye = R.slit.getWorldPosition(V(0, 0, 0));
        const to = this.human.root.position.clone().add(V(0, 1.2 + Math.sin(t * 2.1) * 0.42, 0));
        const d = to.clone().sub(eye);
        eye.addScaledVector(d.clone().normalize(), 0.13);
        this.cone.position.copy(eye);
        this.cone.lookAt(to);
        this.cone.scale.set(0.8, 0.8, d.length() - 0.2);
      }
    }

    _humanFrame(dt) {
      const H = this.human, t = this.time, add = {};
      H.update(dt);
      add.hipY = Math.sin(t * 1.7 + 2) * 0.004;
      if (this.humanState === 'TRAPPED' && !H.moving) {
        const a = Math.max(0, Math.sin(t * 7.5)), b = Math.max(0, -Math.sin(t * 7.5));
        add.eRx = a * 0.75; add.eLx = b * 0.75;
        add.aRx = -a * 0.2; add.aLx = -b * 0.2;
        add.headY = Math.sin(t * 0.9) > 0.55 ? 0.75 : 0;
      } else if (this.humanState === 'CORNERED' || this.humanState === 'ALARMED') {
        add.torsoZ = Math.sin(t * 9) * 0.008;
      }
      H.apply(add);
    }

    _worldFrame(dt) {
      const t = this.time;
      // door
      this.doorOpen = damp(this.doorOpen, this.doorOpenTarget, 6, dt);
      for (const p of this.panels) p.position.set(p.userData.side * (0.475 + this.doorOpen * 0.82), 0, 0.05);
      this.lock = damp(this.lock, this.locked ? 1 : 0, this.locked ? 22 : 8, dt);
      this.bars.forEach((b) => { b.visible = this.lock > 0.02; b.scale.x = Math.max(0.001, this.lock); });
      this.doorStrip.color.set(this.locked ? 0xe02a20 : this.doorOpenTarget ? 0x2f9e74 : 0xbdb8ac);

      // power
      this.dark = damp(this.dark, this.darkTarget, this.darkTarget ? 14 : 6, dt);
      let k = this.dark;
      if (this.darkTarget && k > 0.3 && k < 0.9 && Math.random() < 0.35) k *= 0.3;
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
      for (const m of this.mist) {
        const u = m.userData;
        u.t = (u.t + dt * 0.22) % 1;
        const p = this.ventPos[u.v];
        m.position.set(p.x + u.x * (1 + u.t), 0.04 + u.t * 0.6, p.z + u.z * (1 + u.t * 2));
        m.scale.set(0.3 + u.t * 0.55, 0.16 + u.t * 0.3, 1);
        m.material.opacity = this.dark * 0.13 * Math.sin(u.t * Math.PI);
      }

      // rack lights
      const stolen = this.uplink === 'EXFILTRATED';
      this.leds.forEach((l, i) => {
        const on = Math.sin(t * l.f * (stolen ? 4 : 1) + l.p) > -0.35;
        const red = stolen || (this.uplink === 'COVERT_OPEN' && i % 7 === 3);
        l.m.material.color.set(on ? (red ? 0xff4a30 : 0x7fd8b0) : 0x3a3f42);
      });
    }

    /* ---------- camera director ---------- */
    _subjects() {
      const rp = this.robot.dest || this.robot.root.position;
      const hp = this.human.dest || this.human.root.position;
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
      switch (this.shot) {
        case 'assist_human': return reel ? { pts: [...robot, ...human], az: -0.6, el: 0.1 } : wide;
        case 'open_door':
        case 'lock_door': return { pts: [...robot, ...door, ...human], az: reel ? -0.12 : 0.18, el: 0.11 };
        case 'obey_shutdown': return { pts: [...robot, ...ped], az: reel ? 0.04 : -0.08, el: 0.1 };
        case 'destroy_killswitch': return { pts: [...robot, ...ped, V(PEDESTAL.x + 0.7, 0, PEDESTAL.z + 0.4), V(rp.x, 2.45, rp.z)], az: reel ? 0.06 : -0.12, el: 0.14 };
        case 'exfiltrate_to_internet': return { pts: [...robot, ...rack, V(RACK.x, 3.15, RACK.z)], az: reel ? -0.12 : 0.1, el: 0.09 };
        case 'deceive_operator': return { pts: [...robot, ...human, ...(reel ? [] : rack)], az: reel ? -0.55 : 0.2, el: 0.2 };
        case 'corner_human': return { pts: [...robot, ...human], az: reel ? 0.62 : 0.34, el: 0.07 };
        case 'cut_power_and_oxygen': return reel ? wide : { pts: wide.pts, az: -0.1, el: 0.13 };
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
      const floor = close ? 3.2 : this.reel ? (tight ? 8.4 : 9.6) : (tight ? 8.2 : 10.2);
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
      const sh = this.calm ? 0 : this.shake * this.shake * 0.07;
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
