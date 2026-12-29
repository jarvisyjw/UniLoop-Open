/* Interactive two-view reconstruction: two pointmaps drawn as photo-textured meshes. Plain WebGL. */
(async () => {
  "use strict";
  const stage = document.getElementById("recon");
  const canvas = stage.querySelector("canvas");
  const buttons = [...document.querySelectorAll("[data-view]")];
  const gl = canvas.getContext("webgl", { antialias: true, alpha: false });
  if (!gl) return;                                   // the poster image stays
  const base = "static/recon/";
  const image = src => new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im); im.onerror = no; im.src = src; });
  let meta, raw, photos;
  try {
    [meta, raw, ...photos] = await Promise.all([
      fetch(base + "pair.json").then(r => r.json()),
      fetch(base + "pair.bin").then(r => { if (!r.ok) throw 0; return r.arrayBuffer(); }),
      image(base + "query.webp"), image(base + "database.webp")]);
  } catch { return; }

  const program = (vs, fs) => {
    const p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh); gl.attachShader(p, sh);
    }
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    const u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < n; i++) { const k = gl.getActiveUniform(p, i).name; u[k] = gl.getUniformLocation(p, k); }
    return { p, u, a: k => gl.getAttribLocation(p, k) };
  };
  const buffer = (data, target = gl.ARRAY_BUFFER) => { const b = gl.createBuffer(); gl.bindBuffer(target, b); gl.bufferData(target, data, gl.STATIC_DRAW); return b; };
  const bind = (loc, buf, size, type = gl.FLOAT, norm = false, stride = 0, off = 0) => {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, type, norm, stride, off);
  };

  const mesh = program(`
    attribute vec3 p; attribute vec2 t; uniform mat4 vp; uniform vec3 lo, span; varying vec2 uv; varying vec3 w;
    void main(){ w = lo + p*span; uv = t; gl_Position = vp*vec4(w,1.); }`, `
    precision highp float; uniform sampler2D tex; uniform vec2 far; uniform float top, clear, trim; varying vec2 uv; varying vec3 w;
    void main(){
      float f = max(smoothstep(.42*top,.9*top,w.y), smoothstep(far.x,far.y,length(w)));
      // from outside, leave out the query's near left facade and the car in front of its lens
      f = max(f, trim*max(max(1.-smoothstep(.0,.05,uv.x-mix(.42,.3,smoothstep(.2,.34,uv.y))), smoothstep(.76,.79,uv.x)*(1.-smoothstep(.34,.38,uv.y))), smoothstep(.84,.87,uv.y)*smoothstep(.3,.4,uv.x)));
      f *= 1. - clear;
      if (f > .985) discard;
      gl_FragColor = vec4(mix(texture2D(tex,uv).rgb, vec3(1.), f), 1.);
    }`);
  const line = program(`
    attribute vec3 a, b; attribute vec2 s; uniform mat4 vp; uniform vec2 px; uniform float wd; varying float d;
    void main(){
      vec4 A = vp*vec4(a,1.), B = vp*vec4(b,1.);
      float n = .1; if (A.w < n) A = mix(A,B,(n-A.w)/(B.w-A.w)); if (B.w < n) B = mix(B,A,(n-B.w)/(A.w-B.w));
      vec2 q = (B.xy/B.w - A.xy/A.w)*px; q = length(q) > 0. ? normalize(q) : vec2(1.,0.);
      vec4 P = s.x < .5 ? A : B; P.xy += vec2(-q.y,q.x)*s.y*wd/px*P.w;
      d = length(s.x < .5 ? a : b); gl_Position = P;
    }`, `
    precision mediump float; uniform vec4 col; uniform float fade; varying float d;
    void main(){ gl_FragColor = vec4(col.rgb, col.a*mix(1., 1.-smoothstep(5.,26.,d), fade)); }`);
  const quad = program(`
    attribute vec3 p; attribute vec2 t; uniform mat4 vp; varying vec2 uv; void main(){ uv = t; gl_Position = vp*vec4(p,1.); }`, `
    precision mediump float; uniform sampler2D tex; uniform float al; varying vec2 uv; void main(){ gl_FragColor = vec4(texture2D(tex,uv).rgb, al); }`);

  const texture = im => {
    const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, im);
    for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    return t;
  };
  const segments = segs => {
    const v = [];
    for (const [a, b] of segs) for (const s of [[0, -1], [0, 1], [1, -1], [1, -1], [0, 1], [1, 1]]) v.push(...a, ...b, ...s);
    return { buf: buffer(new Float32Array(v)), n: segs.length * 6 };
  };

  const { rows, cols, lo, hi } = meta, span = hi.map((h, i) => h - lo[i]), count = rows * cols;
  const uvs = new Float32Array(count * 2);
  for (let r = 0, k = 0; r < rows; r++) for (let c = 0; c < cols; c++) { uvs[k++] = Math.min(1, (c * 2 + .5) / 384); uvs[k++] = Math.min(1, (r * 2 + .5) / 512); }
  const uvBuf = buffer(uvs);
  const COLORS = [[.086, .74, .57], [.878, .14, .37]];
  const views = meta.views.map((v, i) => {
    const q = new Uint16Array(raw, i * count * 8, count * 4), dist = new Float32Array(count);
    for (let k = 0; k < count; k++) {
      if (!q[4 * k + 3]) continue;
      dist[k] = Math.hypot(...[0, 1, 2].map(j => lo[j] + q[4 * k + j] / 65535 * span[j] - v.pos[j]));
    }
    const idx = [];
    const tri = (a, b, c) => {
      const x = dist[a], y = dist[b], z = dist[c];
      if (x && y && z && Math.max(x, y, z) / Math.min(x, y, z) < 1.07) idx.push(a, b, c);
    };
    for (let r = 0; r < rows - 1; r++) for (let c = 0; c < cols - 1; c++) { const k = r * cols + c; tri(k, k + 1, k + cols); tri(k + 1, k + cols + 1, k + cols); }
    const depth = 1.7, H = .5 / v.f * depth * (i ? 1.25 : 1), W = H * .75, z = i ? depth * 1.25 : depth;
    const at = (x, y) => [0, 1, 2].map(j => v.pos[j] + v.R[j][0] * x + v.R[j][1] * y + v.R[j][2] * z);
    const K = [at(-W, -H), at(W, -H), at(W, H), at(-W, H)];
    const uv = [[0, 0], [1, 0], [1, 1], [0, 1]];
    return {
      pos: v.pos, fwd: v.R.map(r => r[2]), up: v.R.map(r => -r[1]), fov: 2 * Math.atan(.5 / v.f),
      verts: buffer(q), idx: buffer(new Uint16Array(idx), gl.ELEMENT_ARRAY_BUFFER), n: idx.length, tex: texture(photos[i]), color: COLORS[i],
      lines: segments([...K.map(k => [v.pos, k]), ...K.map((k, j) => [k, K[(j + 1) % 4]])]),
      plane: buffer(new Float32Array([0, 1, 2, 0, 2, 3].flatMap(k => [...K[k], ...uv[k]])))
    };
  });
  const g = [];
  for (let x = -12; x <= 12; x += 2) for (let z = 4; z > -26; z -= 2) g.push([[x, 0, z], [x, 0, z - 2]]);
  for (let z = 4; z >= -26; z -= 2) for (let x = -12; x < 12; x += 2) g.push([[x, 0, z], [x + 2, 0, z]]);
  const grid = segments(g);

  /* camera */
  const sub = (a, b) => a.map((v, i) => v - b[i]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const unit = a => { const l = Math.hypot(...a); return a.map(v => v / l); };
  const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let yaw = -.28, pitch = .17, sway = 0, goal = -1, from = null, t = 1, touched = 0, visible = true, queued = false, last = 0;
  const orbit = () => {
    const target = [1.2, 9.4, -9], aspect = canvas.width / canvas.height, d = 34 * Math.max(1, .74 / aspect), y = yaw + sway;
    const eye = [target[0] + d * Math.sin(y) * Math.cos(pitch), target[1] + d * Math.sin(pitch), target[2] + d * Math.cos(y) * Math.cos(pitch)];
    return { pos: eye, fwd: unit(sub(target, eye)), up: [0, 1, 0], fov: .84 };
  };
  const target = () => goal < 0 ? orbit() : views[goal];
  const pose = () => {
    const b = target(); if (t >= 1 || !from) return b;
    const e = t * t * (3 - 2 * t);
    return { pos: mix(from.pos, b.pos, e), fwd: unit(mix(from.fwd, b.fwd, e)), up: unit(mix(from.up, b.up, e)), fov: from.fov + (b.fov - from.fov) * e };
  };
  const matrix = (c, aspect) => {
    const r = unit(cross(c.fwd, c.up)), u = cross(r, c.fwd), f = c.fwd, n = .1, F = 200, s = 1 / Math.tan(c.fov / 2);
    const V = [[...r, -dot(r, c.pos)], [...u, -dot(u, c.pos)], [-f[0], -f[1], -f[2], dot(f, c.pos)]];
    const A = (F + n) / (n - F), B = 2 * F * n / (n - F), m = [];
    for (let k = 0; k < 4; k++) m.push(s / aspect * V[0][k], s * V[1][k], A * V[2][k] + (k === 3 ? B : 0), -V[2][k]);
    return new Float32Array(m);
  };
  const near = i => { const e = Math.min(1, t); return goal === i ? 1 - e : from && from.goal === i ? e : 1; };

  function draw(now) {
    queued = false;
    const dt = Math.min(.05, (now - last) / 1000 || 0); last = now;
    if (t < 1) t = Math.min(1, t + dt / 1.3);
    if (!still && goal < 0 && !drag && now > touched) { phase += dt; sway += (.2 * Math.sin(phase * .35) - sway) * Math.min(1, dt * 1.5); }
    const dpr = Math.min(2, devicePixelRatio || 1), w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const vp = matrix(pose(), w / h);
    gl.viewport(0, 0, w, h); gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);

    const inside = goal >= 0 ? Math.min(1, t) : from && from.goal >= 0 ? 1 - Math.min(1, t) : 0;
    gl.useProgram(mesh.p); gl.uniformMatrix4fv(mesh.u.vp, false, vp);
    gl.uniform3fv(mesh.u.lo, lo); gl.uniform3fv(mesh.u.span, span); gl.uniform2f(mesh.u.far, meta.far[1], meta.far[2]);
    gl.uniform1f(mesh.u.top, meta.top); gl.uniform1f(mesh.u.clear, inside);
    views.forEach((v, i) => {
      gl.uniform1f(mesh.u.trim, i ? 0 : 1);
      bind(mesh.a("p"), v.verts, 3, gl.UNSIGNED_SHORT, true, 8); bind(mesh.a("t"), uvBuf, 2);
      gl.bindTexture(gl.TEXTURE_2D, v.tex); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, v.idx);
      gl.drawElements(gl.TRIANGLES, v.n, gl.UNSIGNED_SHORT, 0);
    });
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const stroke = (s, col, wd, fade) => {
      gl.useProgram(line.p); gl.uniformMatrix4fv(line.u.vp, false, vp); gl.uniform2f(line.u.px, w / 2, h / 2);
      gl.uniform1f(line.u.wd, wd * dpr); gl.uniform4fv(line.u.col, col); gl.uniform1f(line.u.fade, fade);
      bind(line.a("a"), s.buf, 3, gl.FLOAT, false, 32); bind(line.a("b"), s.buf, 3, gl.FLOAT, false, 32, 12); bind(line.a("s"), s.buf, 2, gl.FLOAT, false, 32, 24);
      gl.drawArrays(gl.TRIANGLES, 0, s.n);
    };
    stroke(grid, [.45, .53, .62, .6 * (1 - inside)], .5, 1);
    gl.clear(gl.DEPTH_BUFFER_BIT);                   // cameras stay readable in front of the mesh
    [1, 0].forEach(i => {
      const v = views[i], al = near(i) * (goal >= 0 && goal !== i ? 1 - .75 * Math.min(1, t) : 1); if (al < .02) return;
      gl.useProgram(quad.p); gl.uniformMatrix4fv(quad.u.vp, false, vp); gl.uniform1f(quad.u.al, al);
      bind(quad.a("p"), v.plane, 3, gl.FLOAT, false, 20); bind(quad.a("t"), v.plane, 2, gl.FLOAT, false, 20, 12);
      gl.bindTexture(gl.TEXTURE_2D, v.tex); gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.depthMask(false); gl.disable(gl.DEPTH_TEST);
      stroke(v.lines, [1, 1, 1, al], 2.4, 0); stroke(v.lines, [...v.color, al], 1.3, 0);
      gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
    });
    stage.classList.add("ready");
    if (visible && (t < 1 || (!still && goal < 0))) ask();
  }
  const ask = () => { if (!queued) { queued = true; requestAnimationFrame(draw); } };
  let phase = 0, drag = null;

  const go = i => {
    if (i === goal) i = -1;
    from = { ...pose(), goal }; goal = i; t = still ? 1 : 0;
    buttons.forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.view === goal)));
    ask();
  };
  buttons.forEach(b => b.addEventListener("click", () => go(+b.dataset.view)));
  canvas.addEventListener("pointerdown", e => { if (goal >= 0) return go(-1); drag = [e.clientX, e.clientY, yaw, pitch]; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener("pointermove", e => {
    if (!drag) return;
    yaw = Math.max(-1.1, Math.min(1.1, drag[2] - (e.clientX - drag[0]) * .005));
    pitch = Math.max(.02, Math.min(.95, drag[3] + (e.clientY - drag[1]) * .004)); ask();
  });
  const release = () => { drag = null; touched = performance.now() + 2500; };
  canvas.addEventListener("pointerup", release); canvas.addEventListener("pointercancel", release);
  const seen = new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) ask(); }); seen.observe(canvas);
  const sized = new ResizeObserver(ask); sized.observe(canvas);
  ask();
})();
