/* The viewer of virtualmodelcontrol's 3D grasp scenes (vmc.viz.grasp_scene): WebGL, no
   dependency; where WebGL is missing, the same triangles on a 2D canvas, sorted back to front
   (slower, the same controls). Drag to turn, scroll to zoom once clicked, double-click to reset.
   VMCScene.mount(element, scene, options) returns a view with update(scene, keepView),
   setGates(gates), setFrame(index), resetView(), png() and picture(width, height), a still image
   as a data URL. With options.bare the view has no buttons and no legend. The scene holds every
   number of the model; the viewer only draws it. */
(function () {
  "use strict";
  if (window.VMCScene) return;

  // ------------------------------------------------------------------ vectors and matrices
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function mul(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function cross(a, b) {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  }
  function length(a) { return Math.sqrt(dot(a, a)); }
  function unit(a) { var l = length(a); return l > 1e-12 ? mul(a, 1 / l) : [0, 0, 1]; }
  function lerp(a, b, s) { return add(a, mul(sub(b, a), s)); }
  function at(flat, i) { return [flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]]; }
  function basis(d) {
    var a = Math.abs(d[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
    var u = unit(cross(d, a));
    return [u, cross(d, u)];
  }
  function perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1,
            0, 0, 2 * far * near * nf, 0];
  }
  function lookAt(eye, target, up) {
    var z = unit(sub(eye, target)), x = unit(cross(up, z)), y = cross(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
            -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
  }
  function mulMat(a, b) {  // column-major
    var o = new Array(16);
    for (var c = 0; c < 4; c++) {
      for (var r = 0; r < 4; r++) {
        o[4 * c + r] = a[r] * b[4 * c] + a[4 + r] * b[4 * c + 1] + a[8 + r] * b[4 * c + 2] +
                       a[12 + r] * b[4 * c + 3];
      }
    }
    return o;
  }
  function apply(m, p) {
    return [m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
            m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
            m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
            m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15]];
  }

  // ------------------------------------------------------------------ colors
  function rgb(hex) {
    var h = hex.replace("#", "");
    return [parseInt(h.slice(0, 2), 16) / 255, parseInt(h.slice(2, 4), 16) / 255,
            parseInt(h.slice(4, 6), 16) / 255];
  }
  function lighten(c, s) { return [c[0] + (1 - c[0]) * s, c[1] + (1 - c[1]) * s, c[2] + (1 - c[2]) * s]; }
  function darken(c, s) { return [c[0] * (1 - s), c[1] * (1 - s), c[2] * (1 - s)]; }

  // ------------------------------------------------------------------ meshes
  function Mesh() { this.p = []; this.n = []; this.i = []; }
  Mesh.prototype.vertex = function (p, n) {
    this.p.push(p[0], p[1], p[2]); this.n.push(n[0], n[1], n[2]);
    return this.p.length / 3 - 1;
  };
  Mesh.prototype.quad = function (a, b, c, d) { this.i.push(a, b, c, a, c, d); };

  function sphere(m, c, r, lon, lat) {
    var base = m.p.length / 3;
    for (var i = 0; i <= lat; i++) {
      var th = Math.PI * i / lat - Math.PI / 2;
      for (var j = 0; j <= lon; j++) {
        var ph = 2 * Math.PI * j / lon;
        var n = [Math.cos(th) * Math.cos(ph), Math.cos(th) * Math.sin(ph), Math.sin(th)];
        m.vertex(add(c, mul(n, r)), n);
      }
    }
    for (i = 0; i < lat; i++) {
      for (j = 0; j < lon; j++) {
        var a = base + i * (lon + 1) + j, b = a + lon + 1;
        m.quad(a, a + 1, b + 1, b);
      }
    }
  }

  function tube(m, a, b, r, sides, caps) {
    var d = sub(b, a);
    if (length(d) < 1e-9) return;
    var w = unit(d), uv = basis(w), base = m.p.length / 3, j, t;
    for (j = 0; j <= sides; j++) {
      t = 2 * Math.PI * j / sides;
      var n = add(mul(uv[0], Math.cos(t)), mul(uv[1], Math.sin(t)));
      m.vertex(add(a, mul(n, r)), n);
      m.vertex(add(b, mul(n, r)), n);
    }
    for (j = 0; j < sides; j++) {
      var k = base + 2 * j;
      m.quad(k, k + 2, k + 3, k + 1);
    }
    if (!caps) return;
    [[a, mul(w, -1)], [b, w]].forEach(function (end) {
      var center = m.vertex(end[0], end[1]), first = m.p.length / 3;
      for (j = 0; j <= sides; j++) {
        t = 2 * Math.PI * j / sides;
        m.vertex(add(end[0], mul(add(mul(uv[0], Math.cos(t)), mul(uv[1], Math.sin(t))), r)), end[1]);
      }
      for (j = 0; j < sides; j++) m.i.push(center, first + j, first + j + 1);
    });
  }

  function capsules(m, pts, r) {  // a sphere at each point, a cylinder between them
    for (var k = 0; k < pts.length; k++) {
      sphere(m, pts[k], r, 20, 10);
      if (k > 0) tube(m, pts[k - 1], pts[k], r, 20, false);
    }
  }

  function torus(m, c, axis, R, r) {
    var uv = basis(unit(axis)), w = unit(axis), base = m.p.length / 3, big = 32, small = 8, i, j;
    for (i = 0; i <= big; i++) {
      var a = 2 * Math.PI * i / big, dir = add(mul(uv[0], Math.cos(a)), mul(uv[1], Math.sin(a)));
      for (j = 0; j <= small; j++) {
        var b = 2 * Math.PI * j / small, n = add(mul(dir, Math.cos(b)), mul(w, Math.sin(b)));
        m.vertex(add(add(c, mul(dir, R)), mul(n, r)), n);
      }
    }
    for (i = 0; i < big; i++) {
      for (j = 0; j < small; j++) {
        var k = base + i * (small + 1) + j, l = k + small + 1;
        m.quad(k, l, l + 1, k + 1);
      }
    }
  }

  function sweep(m, path, r, sides) {  // a tube along a polyline, its frame carried along
    if (path.length < 2) return;
    var u = basis(unit(sub(path[1], path[0])))[0], base = m.p.length / 3, k, j;
    for (k = 0; k < path.length; k++) {
      var t = unit(sub(path[Math.min(k + 1, path.length - 1)], path[Math.max(k - 1, 0)]));
      u = unit(sub(u, mul(t, dot(u, t))));
      var v = cross(t, u);
      for (j = 0; j <= sides; j++) {
        var a = 2 * Math.PI * j / sides, n = add(mul(u, Math.cos(a)), mul(v, Math.sin(a)));
        m.vertex(add(path[k], mul(n, r)), n);
      }
    }
    for (k = 0; k < path.length - 1; k++) {
      for (j = 0; j < sides; j++) {
        var i0 = base + k * (sides + 1) + j, i1 = i0 + sides + 1;
        m.quad(i0, i1, i1 + 1, i0 + 1);
      }
    }
  }

  function spring(m, a, b, coil, wire) {  // a coil spring from a to b, with straight leads
    var d = sub(b, a), L = length(d);
    if (L < 0.5) return;
    var w = unit(d), uv = basis(w), lead = Math.min(0.18 * L, 3.0);
    var c0 = add(a, mul(w, lead)), c1 = sub(b, mul(w, lead));
    var turns = Math.max(3, Math.min(9, Math.round((L - 2 * lead) / 3.2)));
    var R = Math.min(coil, 0.32 * L), steps = turns * 14, path = [a, c0];
    for (var s = 1; s < steps; s++) {
      var f = s / steps, ang = 2 * Math.PI * turns * f, ramp = Math.min(1, Math.min(f, 1 - f) * 10);
      var off = add(mul(uv[0], Math.cos(ang)), mul(uv[1], Math.sin(ang)));
      path.push(add(lerp(c0, c1, f), mul(off, R * ramp)));
    }
    path.push(c1, b);
    sweep(m, path, wire, 6);
  }

  function smooth(m, from) {  // vertex normals from the faces around, weighted by area
    var n = m.n, p = m.p, idx = m.i, k;
    for (k = 3 * from; k < n.length; k++) n[k] = 0;
    for (k = 0; k < idx.length; k += 3) {
      var a = idx[k];
      if (a < from) continue;
      var pa = at(p, a), fn = cross(sub(at(p, idx[k + 1]), pa), sub(at(p, idx[k + 2]), pa));
      for (var s = 0; s < 3; s++) {
        var v = idx[k + s];
        n[3 * v] += fn[0]; n[3 * v + 1] += fn[1]; n[3 * v + 2] += fn[2];
      }
    }
    for (k = from; k < p.length / 3; k++) {
      var u = unit(at(n, k));
      n[3 * k] = u[0]; n[3 * k + 1] = u[1]; n[3 * k + 2] = u[2];
    }
  }

  function roundedBox(m, center, axes, half, e) {  // a superellipsoid close to a box
    var rows = 20, cols = 40, base = m.p.length / 3, i, j;
    if (dot(cross(axes[0], axes[1]), axes[2]) < 0) axes = [axes[0], axes[1], mul(axes[2], -1)];
    function pw(x, k) { return (x < 0 ? -1 : 1) * Math.pow(Math.abs(x), k); }
    for (i = 0; i <= rows; i++) {
      var u = -Math.PI / 2 + Math.PI * i / rows;
      for (j = 0; j <= cols; j++) {
        var v = -Math.PI + 2 * Math.PI * j / cols;
        var x = half[0] * pw(Math.cos(u), e) * pw(Math.cos(v), e);
        var y = half[1] * pw(Math.cos(u), e) * pw(Math.sin(v), e);
        var z = half[2] * pw(Math.sin(u), e);
        m.vertex(add(add(add(center, mul(axes[0], x)), mul(axes[1], y)), mul(axes[2], z)), [0, 0, 0]);
      }
    }
    for (i = 0; i < rows; i++) {
      for (j = 0; j < cols; j++) {
        var a = base + i * (cols + 1) + j, b = a + cols + 1;
        m.quad(a, a + 1, b + 1, b);
      }
    }
    smooth(m, base);
  }

  function objectMesh(m, obj, meshes) {
    var verts = obj.vertices, faces = obj.faces, tf = obj.transform, base = m.p.length / 3, k;
    if (obj.mesh) { verts = meshes[obj.mesh].vertices; faces = meshes[obj.mesh].faces; }
    for (k = 0; k < verts.length / 3; k++) {
      var v = at(verts, k);
      if (tf) {  // row-major 4x4
        v = [tf[0] * v[0] + tf[1] * v[1] + tf[2] * v[2] + tf[3],
             tf[4] * v[0] + tf[5] * v[1] + tf[6] * v[2] + tf[7],
             tf[8] * v[0] + tf[9] * v[1] + tf[10] * v[2] + tf[11]];
      }
      m.vertex(v, [0, 0, 0]);
    }
    for (k = 0; k < faces.length; k++) m.i.push(base + faces[k]);
    smooth(m, base);
  }

  // ------------------------------------------------------------------ WebGL
  var VS = [
    "attribute vec3 aPos; attribute vec3 aNor;",
    "uniform mat4 uProj; uniform mat4 uView; uniform mat3 uNormal;",
    "varying vec3 vN; varying vec3 vP;",
    "void main() { vec4 p = uView * vec4(aPos, 1.0); vP = p.xyz; vN = uNormal * aNor;",
    "  gl_Position = uProj * p; }"
  ].join("\n");
  var FS = [
    "precision mediump float;",
    "varying vec3 vN; varying vec3 vP;",
    "uniform vec4 uColor; uniform float uRim; uniform float uDark;",
    "void main() {",
    "  vec3 n = normalize(vN); if (!gl_FrontFacing) n = -n;",
    "  vec3 v = normalize(-vP);",
    "  vec3 key = normalize(vec3(-0.45, 0.65, 0.62)); vec3 fill = normalize(vec3(0.65, -0.15, 0.75));",
    "  float hemi = 0.5 + 0.5 * n.y;",
    "  vec3 c = uColor.rgb * (0.30 + 0.14 * hemi + 0.58 * max(dot(n, key), 0.0)",
    "                         + 0.20 * max(dot(n, fill), 0.0));",
    "  c += vec3(0.13 + 0.05 * uDark) * pow(max(dot(n, normalize(key + v)), 0.0), 42.0);",
    "  float rim = 1.0 - max(dot(n, v), 0.0);",
    "  c *= 1.0 - uRim * rim * rim;",
    "  gl_FragColor = vec4(c * uColor.a, uColor.a);",
    "}"
  ].join("\n");

  function program(gl) {
    function shader(type, src) {
      var s = gl.createShader(type);
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    var p = gl.createProgram();
    gl.attachShader(p, shader(gl.VERTEX_SHADER, VS));
    gl.attachShader(p, shader(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    var u = {};
    ["uProj", "uView", "uNormal", "uColor", "uRim", "uDark"].forEach(function (n) {
      u[n] = gl.getUniformLocation(p, n);
    });
    return { id: p, u: u, pos: gl.getAttribLocation(p, "aPos"), nor: gl.getAttribLocation(p, "aNor") };
  }

  function upload(gl, m, wide) {
    if (!m.i.length) return null;
    var big = m.p.length / 3 > 65535;
    if (big && !wide) return null;
    var b = { count: m.i.length, type: big ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT };
    b.p = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b.p);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(m.p), gl.STATIC_DRAW);
    b.n = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b.n);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(m.n), gl.STATIC_DRAW);
    b.i = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b.i);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, big ? new Uint32Array(m.i) : new Uint16Array(m.i),
                  gl.STATIC_DRAW);
    return b;
  }

  function release(gl, items) {
    items.forEach(function (it) {
      gl.deleteBuffer(it.buf.p); gl.deleteBuffer(it.buf.n); gl.deleteBuffer(it.buf.i);
    });
  }

  // ------------------------------------------------------------------ 2D canvas, without WebGL
  function upload2d(m) { return m.i.length ? { p: m.p, n: m.n, i: m.i } : null; }

  var KEY = unit([-0.45, 0.65, 0.62]), FILL = unit([0.65, -0.15, 0.75]);
  function shade(color, n, v, rim, dark) {  // the fragment shader's light, once per triangle
    var d = 0.30 + 0.14 * (0.5 + 0.5 * n[1]) + 0.58 * Math.max(dot(n, KEY), 0) +
            0.20 * Math.max(dot(n, FILL), 0);
    var s = (0.13 + 0.05 * (dark ? 1 : 0)) * Math.pow(Math.max(dot(n, unit(add(KEY, v))), 0), 42);
    var r = 1 - Math.max(dot(n, v), 0), k = 1 - rim * r * r;
    return color.map(function (c) { return Math.round(255 * Math.max(0, Math.min(1, (c * d + s) * k))); });
  }

  function draw2d(ctx, canvas, cam, items, dark) {
    var w = canvas.width, h = canvas.height, V = cam.view, tris = [];
    function rot(n) {
      return [V[0] * n[0] + V[4] * n[1] + V[8] * n[2], V[1] * n[0] + V[5] * n[1] + V[9] * n[2],
              V[2] * n[0] + V[6] * n[1] + V[10] * n[2]];
    }
    items.forEach(function (it) {
      if (it.alpha < 0.02) return;  // a closed gate
      var a = it.kind === "object" ? it.alpha : 0.15 + 0.85 * Math.max(0, Math.min(1, it.alpha));
      var b = it.buf, view = [], screen = [];
      for (var j = 0; j < b.p.length / 3; j++) {
        var q = apply(V, at(b.p, j)), c = apply(cam.proj, q);
        view.push(q);
        screen.push(c[3] > 0 ? [(c[0] / c[3] * 0.5 + 0.5) * w, (0.5 - c[1] / c[3] * 0.5) * h] : null);
      }
      for (var k = 0; k < b.i.length; k += 3) {
        var i0 = b.i[k], i1 = b.i[k + 1], i2 = b.i[k + 2];
        if (!screen[i0] || !screen[i1] || !screen[i2]) continue;
        var mid = mul(add(add(view[i0], view[i1]), view[i2]), 1 / 3), v = unit(mul(mid, -1));
        var n = unit(rot(add(add(at(b.n, i0), at(b.n, i1)), at(b.n, i2))));
        if (dot(n, v) < 0) n = mul(n, -1);  // both sides lit, as in WebGL
        tris.push({ z: mid[2], pts: [screen[i0], screen[i1], screen[i2]], solid: a >= 0.999,
                    fill: "rgba(" + shade(it.color, n, v, it.rim, dark).join(",") + "," + a + ")" });
      }
    });
    tris.sort(function (s, t) { return s.z - t.z; });  // the farthest first
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineJoin = "round";
    ctx.lineWidth = 0.6;
    tris.forEach(function (t) {
      ctx.beginPath();
      ctx.moveTo(t.pts[0][0], t.pts[0][1]);
      ctx.lineTo(t.pts[1][0], t.pts[1][1]);
      ctx.lineTo(t.pts[2][0], t.pts[2][1]);
      ctx.closePath();
      ctx.fillStyle = t.fill;
      ctx.fill();
      if (t.solid) { ctx.strokeStyle = t.fill; ctx.stroke(); }  // hides the seams between triangles
    });
  }

  // ------------------------------------------------------------------ the page
  var CSS = [
    ".vmc-scene{position:relative;margin:.3em 0 1em;font:11px/1.35 system-ui,-apple-system,'Segoe UI',sans-serif}",
    ".vmc-stage{position:relative;border-radius:8px;overflow:hidden;border:1px solid rgba(127,127,127,.22)}",
    ".vmc-stage canvas{display:block;width:100%;height:100%;touch-action:pan-y;cursor:grab;outline:none}",
    ".vmc-stage canvas:active{cursor:grabbing}",
    ".vmc-stage canvas:focus-visible{box-shadow:inset 0 0 0 2px rgba(80,140,220,.7)}",
    ".vmc-labels{position:absolute;inset:0;pointer-events:none}",
    ".vmc-labels span{position:absolute;transform:translate(-50%,-50%);font-size:10.5px;white-space:nowrap;",
    "padding:0 2px;border-radius:3px;background:rgba(255,255,255,.55)}",
    ".vmc-tools{position:absolute;right:5px;top:5px;display:flex;gap:3px}",
    ".vmc-tools button,.vmc-bar button{width:24px;height:22px;padding:0;display:grid;place-items:center;",
    "border-radius:5px;border:1px solid rgba(127,127,127,.35);background:rgba(255,255,255,.7);color:inherit;cursor:pointer}",
    ".vmc-tools svg,.vmc-bar svg{width:14px;height:14px}",
    ".vmc-tools button[aria-pressed=false]{opacity:.5}",
    ".vmc-legend{position:absolute;left:6px;top:5px;display:flex;flex-wrap:wrap;gap:1px 9px;padding:2px 6px;",
    "border-radius:5px;background:rgba(255,255,255,.6);max-width:calc(100% - 100px);pointer-events:none}",
    ".vmc-narrow .vmc-legend{position:static;max-width:none;background:none;padding:4px 0 0}",
    ".vmc-dark .vmc-labels span,.vmc-dark .vmc-legend{background:rgba(24,26,32,.6)}",
    ".vmc-dark .vmc-tools button,.vmc-dark .vmc-bar button{background:rgba(30,33,40,.8)}",
    ".vmc-narrow.vmc-dark .vmc-legend{background:none}",
    ".vmc-legend i{display:inline-block;width:12px;height:6px;border-radius:3px;margin-right:4px;vertical-align:middle}",
    ".vmc-legend i.ring{width:7px;height:7px;border-radius:50%;background:none!important;border:2px solid}",
    ".vmc-legend i.object{opacity:.6}",
    ".vmc-bar{display:flex;align-items:center;gap:6px;margin-top:4px}",
    ".vmc-bar input{flex:1;min-width:0}",
    ".vmc-bar span{min-width:4.5em;text-align:right;font-variant-numeric:tabular-nums}",
    ".vmc-error{padding:1em;opacity:.8}"
  ].join("");

  var ICONS = {
    reset: '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/>',
    labels: '<path d="M20.6 13.4l-7.2 7.2a2 2 0 0 1-2.8 0L3 13V3h10l7.6 7.6a2 2 0 0 1 0 2.8z"/>' +
            '<circle cx="7.5" cy="7.5" r="1.2"/>',
    png: '<path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M5 21h14"/>',
    play: '<path d="M7 4v16l13-8z" fill="currentColor"/>',
    pause: '<path d="M7 4v16M17 4v16" stroke-width="3"/>'
  };

  function icon(name) {
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" ' +
           'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + ICONS[name] + "</svg>";
  }

  function style() {
    if (document.getElementById("vmc-scene-style")) return;
    var s = document.createElement("style");
    s.id = "vmc-scene-style"; s.textContent = CSS;
    document.head.appendChild(s);
  }

  function luminance(css) {
    var m = css.match(/[\d.]+/g);
    if (!m || m.length < 3) return 0;
    return (0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]) / 255;
  }

  function el(tag, cls, parent, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }

  // ------------------------------------------------------------------ the view
  var FOVY = 26 * Math.PI / 180;

  function mount(host, scene, options) {
    options = options || {};
    style();
    var height = host.style.height || "360px";
    host.style.height = "";
    host.classList.add("vmc-scene");
    var stage = el("div", "vmc-stage", host);
    stage.style.height = height;
    var canvas = el("canvas", "", stage);
    canvas.tabIndex = 0;
    canvas.setAttribute("role", "img");
    canvas.title = "Drag to turn; click, then scroll to zoom; double-click to reset";
    var labels = el("div", "vmc-labels", stage);
    var tools = el("div", "vmc-tools", stage);
    var legend = el("div", "vmc-legend", host), bar = el("div", "vmc-bar", host);
    var gl = canvas.getContext("webgl", { antialias: true, premultipliedAlpha: true, alpha: true });
    var ctx = gl ? null : canvas.getContext("2d");  // without WebGL: the 2D canvas
    if (!gl && !ctx) {
      stage.innerHTML = "";
      el("div", "vmc-error", stage, "This 3D view needs a canvas, which this browser does not offer.");
      return null;
    }
    var wide = gl ? !!gl.getExtension("OES_element_index_uint") : true;
    var prog = gl ? program(gl) : null;
    var state = { scene: null, frame: 0, gates: {}, az: 0, el: 0, zoom: 1, labels: !!options.labels,
                  items: [], dark: false, fit: null, dist: 0, aspect: 0, playing: false, raf: 0,
                  active: false };
    var play = null, slider = null, clock = null;

    function button(parent, name, label, action) {
      var b = el("button", "", parent);
      b.type = "button"; b.title = label; b.setAttribute("aria-label", label);
      b.innerHTML = icon(name);
      b.addEventListener("click", function (ev) { ev.stopPropagation(); action(b); });
      return b;
    }
    button(tools, "reset", "Reset the view", function () { resetView(); });
    button(tools, "labels", "Names of the digits", function (b) {
      state.labels = !state.labels; b.setAttribute("aria-pressed", String(state.labels)); draw();
    }).setAttribute("aria-pressed", String(state.labels));
    button(tools, "png", "Save as PNG", function () { png(); });
    if (options.bare) tools.style.display = "none";

    function gate(group) {
      var g = state.gates[group];
      if (g === undefined) return 1;
      if (typeof g === "number") return g;
      return g.length > 1 ? g[Math.min(state.frame, g.length - 1)] : g[0];
    }

    function frameOf(s, i) { return s.frames[Math.min(i, s.frames.length - 1)]; }

    function points(s) {  // every point to keep in view, over every frame
      var pts = [];
      s.frames.forEach(function (f) { f.digits.forEach(function (d) { pts.push.apply(pts, d); }); });
      var obj = new Mesh();
      objectMesh(obj, s.object, s.meshes || {});
      for (var k = 0; k < obj.p.length / 3; k++) pts.push(at(obj.p, k));
      var p = s.palm;
      [-1, 1].forEach(function (a) { [-1, 1].forEach(function (b) { [-1, 1].forEach(function (c) {
        pts.push(add(add(add(p.center, mul(p.axes[0], a * p.half[0])), mul(p.axes[1], b * p.half[1])),
                     mul(p.axes[2], c * p.half[2])));
      }); }); });
      return pts;
    }

    function bounds(s) {
      var pts = points(s), lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9], r = 0;
      pts.forEach(function (p) {
        for (var a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a]); hi[a] = Math.max(hi[a], p[a]); }
      });
      var c = mul(add(lo, hi), 0.5);
      pts.forEach(function (p) { r = Math.max(r, length(sub(p, c))); });
      return { center: c, radius: r + s.radius, points: pts };
    }

    function axes() {
      var cam = state.scene.camera, F = unit(cam.front), U = unit(cam.up), S = unit(cross(U, F));
      if (cam.side && dot(S, cam.side) < 0) S = mul(S, -1);
      return [F, S, U];
    }

    function direction(az, elv) {
      var ax = axes(), a = az * Math.PI / 180, e = Math.max(-85, Math.min(85, elv)) * Math.PI / 180;
      return add(mul(add(mul(ax[0], Math.cos(a)), mul(ax[1], Math.sin(a))), Math.cos(e)),
                 mul(ax[2], Math.sin(e)));
    }

    function top() {  // the pixels at the top that the legend and the buttons cover
      return options.bare ? 0 : Math.min(0.2 * canvas.clientHeight, 30);
    }

    function fit(dir, up, aspect) {  // the distance at which the default view shows it all
      var f = state.fit, z = dir, x = unit(cross(up, z)), y = cross(z, x), pad = state.scene.radius;
      var ty = Math.tan(FOVY / 2) * (1 - top() / Math.max(canvas.clientHeight, 1)), tx = Math.tan(FOVY / 2) * aspect, d = 0;
      f.points.forEach(function (p) {
        var q = sub(p, f.center), depth = dot(q, z);
        d = Math.max(d, depth + (Math.abs(dot(q, x)) + pad) / tx,
                     depth + (Math.abs(dot(q, y)) + pad) / ty);
      });
      return 1.06 * d;
    }

    function camera() {
      var cam = state.scene.camera, U = axes()[2], f = state.fit;
      var aspect = canvas.width / Math.max(canvas.height, 1);
      if (!state.dist || state.aspect !== aspect) {
        state.dist = fit(direction(cam.azimuth, cam.elevation), U, aspect);
        state.aspect = aspect;
      }
      var dir = direction(cam.azimuth + state.az, cam.elevation + state.el);
      var dist = state.dist / state.zoom, eye = add(f.center, mul(dir, dist));
      var proj = perspective(FOVY, aspect, Math.max(1, dist - 3 * f.radius), dist + 3 * f.radius);
      proj[9] += top() / Math.max(canvas.clientHeight, 1);  // shifts the view down, below the legend
      return { proj: proj, view: lookAt(eye, f.center, U) };
    }

    function build() {
      var s = state.scene, f = frameOf(s, state.frame), dark = state.dark, r = s.radius;
      if (gl) release(gl, state.items);
      var items = [];
      function put(mesh, color, alpha, kind, rim) {
        var buf = gl ? upload(gl, mesh, wide) : upload2d(mesh);
        if (buf) items.push({ buf: buf, color: color, alpha: alpha, kind: kind, rim: rim });
      }
      function tone(hex) { var c = rgb(hex); return dark ? lighten(c, 0.18) : c; }
      // the palm and the wrist
      var palm = new Mesh(), p = s.palm;
      roundedBox(palm, p.center, p.axes, p.half, 0.28);
      put(palm, tone(p.color), 1, "solid", 0.35);
      if (s.wrist) {
        var wrist = new Mesh();
        tube(wrist, s.wrist.from, s.wrist.to, s.wrist.radius, 32, true);
        put(wrist, tone(s.wrist.color), 1, "solid", 0.35);
      }
      // the digits
      s.digits.forEach(function (d, k) {
        var m = new Mesh();
        capsules(m, f.digits[k], d.radius || r);
        put(m, tone(d.color), 1, "solid", 0.3);
      });
      // rings on the joints that posture springs hold, by group
      var rings = {};
      s.rings.forEach(function (ring) {
        var k = -1;
        s.digits.forEach(function (d, i) { if (d.name === ring.digit) k = i; });
        if (k < 0) return;
        var pts = f.digits[k], m = rings[ring.group] || (rings[ring.group] = new Mesh());
        var around = (s.digits[k].radius || r) + 2.4;
        for (var i = 0; i < pts.length - 1; i++) {
          var axis = unit(sub(pts[i + 1], pts[i]));
          if (i > 0) axis = unit(add(axis, unit(sub(pts[i], pts[i - 1]))));
          torus(m, pts[i], axis, around, 1.1);
        }
      });
      Object.keys(rings).forEach(function (g) { put(rings[g], tone(s.colors.posture), gate(g), "ring", 0.1); });
      // the contact springs, from each pad to its rest inside the object
      var coils = {}, dots = {};
      s.springs.forEach(function (sp, k) {
        var ends = f.springs[k];
        if (!ends) return;
        var m = coils[sp.group] || (coils[sp.group] = new Mesh());
        var d = dots[sp.group] || (dots[sp.group] = new Mesh());
        spring(m, ends[0], ends[1], Math.min(3.2, 0.4 * r), 0.6);
        sphere(d, ends[1], 1.8, 12, 6);
      });
      Object.keys(coils).forEach(function (g) {
        put(coils[g], tone(s.colors.contact), gate(g), "spring", 0.15);
        put(dots[g], darken(tone(s.colors.contact), 0.25), gate(g), "spring", 0.1);
      });
      // the object, last, translucent
      var obj = new Mesh();
      objectMesh(obj, s.object, s.meshes || {});
      put(obj, tone(s.object.color), dark ? 0.34 : 0.3, "object", 0.0);
      state.items = items;
    }

    function draw() {
      if (!state.scene) return;
      var dark = luminance(getComputedStyle(host).color) > 0.55;
      if (dark !== state.dark) { state.dark = dark; host.classList.toggle("vmc-dark", dark); build(); }
      if (!gl) {
        var flat = camera();
        draw2d(ctx, canvas, flat, state.items, state.dark);
        placeLabels(flat);
        return;
      }
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(prog.id);
      var cam = camera(), v = cam.view;
      gl.uniformMatrix4fv(prog.u.uProj, false, cam.proj);
      gl.uniformMatrix4fv(prog.u.uView, false, v);
      gl.uniformMatrix3fv(prog.u.uNormal, false, [v[0], v[1], v[2], v[4], v[5], v[6], v[8], v[9], v[10]]);
      gl.uniform1f(prog.u.uDark, state.dark ? 1 : 0);
      gl.enableVertexAttribArray(prog.pos);
      gl.enableVertexAttribArray(prog.nor);
      function render(it, cull) {
        var a = it.kind === "object" ? it.alpha : 0.15 + 0.85 * Math.max(0, Math.min(1, it.alpha));
        gl.uniform4f(prog.u.uColor, it.color[0], it.color[1], it.color[2], a);
        gl.uniform1f(prog.u.uRim, it.rim);
        gl.bindBuffer(gl.ARRAY_BUFFER, it.buf.p);
        gl.vertexAttribPointer(prog.pos, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ARRAY_BUFFER, it.buf.n);
        gl.vertexAttribPointer(prog.nor, 3, gl.FLOAT, false, 0, 0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, it.buf.i);
        if (cull) { gl.enable(gl.CULL_FACE); gl.cullFace(cull); } else gl.disable(gl.CULL_FACE);
        gl.drawElements(gl.TRIANGLES, it.buf.count, it.buf.type, 0);
      }
      var solid = [], faded = [], object = [];
      state.items.forEach(function (it) {
        if (it.alpha < 0.02) return;  // a closed gate
        if (it.kind === "object") object.push(it);
        else if (it.kind === "solid" || it.alpha >= 0.999) solid.push(it);
        else faded.push(it);
      });
      gl.depthMask(true);
      solid.forEach(function (it) { render(it, null); });
      gl.depthMask(false);
      faded.forEach(function (it) { render(it, null); });
      object.forEach(function (it) { render(it, gl.FRONT); render(it, gl.BACK); });
      gl.depthMask(true);
      placeLabels(cam);
    }

    function placeLabels(cam) {
      labels.innerHTML = "";
      if (!state.labels) return;
      var s = state.scene, f = frameOf(s, state.frame), w = canvas.clientWidth, h = canvas.clientHeight;
      var m = mulMat(cam.proj, cam.view), boxes = [];
      function screen(q) {
        var p = apply(m, q);
        return p[3] <= 0 ? null : [(p[0] / p[3] * 0.5 + 0.5) * w, (0.5 - p[1] / p[3] * 0.5) * h];
      }
      var middle = screen(state.fit.center);
      s.digits.forEach(function (d, k) {
        var pts = f.digits[k], tip = screen(pts[pts.length - 1]);
        if (!tip || !middle) return;
        var dx = tip[0] - middle[0], dy = tip[1] - middle[1], dl = Math.hypot(dx, dy) || 1;
        var x = tip[0] + 22 * dx / dl, y = tip[1] + 16 * dy / dl;
        var bw = 6 * d.name.length + 6, bh = 14;
        for (var tries = 0; tries < 8; tries++) {  // step aside from the names placed before
          var hit = boxes.some(function (b) {
            return Math.abs(b[0] - x) < (b[2] + bw) / 2 && Math.abs(b[1] - y) < bh;
          });
          if (!hit) break;
          y += (tries % 2 ? -1 : 1) * bh * (tries + 1);
        }
        if (x < bw / 2 || y < bh / 2 || x > w - bw / 2 || y > h - bh / 2) return;
        boxes.push([x, y, bw]);
        var span = el("span", "", labels, d.name);
        span.style.left = x + "px"; span.style.top = y + "px";
      });
    }

    var pending = 0;
    function redraw() {
      if (pending) return;
      pending = requestAnimationFrame(function () { pending = 0; draw(); });
    }

    function resize() {
      var ratio = Math.min(window.devicePixelRatio || 1, 2);
      var w = Math.max(1, Math.round(canvas.clientWidth * ratio));
      var h = Math.max(1, Math.round(canvas.clientHeight * ratio));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      host.classList.toggle("vmc-narrow", canvas.clientWidth < 520);
      redraw();
    }

    function resetView() { state.az = 0; state.el = 0; state.zoom = 1; redraw(); }

    function picture(width, height) {  // in pixels
      var w = canvas.width, h = canvas.height;
      canvas.width = width; canvas.height = height;
      draw();
      var url = canvas.toDataURL("image/png");
      canvas.width = w; canvas.height = h;
      draw();
      return url;
    }

    function png() {
      var a = document.createElement("a");
      a.href = picture(2 * canvas.width, 2 * canvas.height);
      a.download = (state.scene.title || "grasp").replace(/[^\w.-]+/g, "_") + ".png";
      document.body.appendChild(a); a.click(); a.remove();
    }

    // turning, zooming, keys
    var pointers = {}, last = null, spread = 0;
    canvas.addEventListener("pointerdown", function (ev) {
      pointers[ev.pointerId] = [ev.clientX, ev.clientY];
      state.active = true;
      canvas.setPointerCapture(ev.pointerId);
      last = [ev.clientX, ev.clientY];
      var ids = Object.keys(pointers);
      if (ids.length === 2) {
        var a = pointers[ids[0]], b = pointers[ids[1]];
        spread = Math.hypot(a[0] - b[0], a[1] - b[1]);
      }
    });
    canvas.addEventListener("pointermove", function (ev) {
      if (!(ev.pointerId in pointers) || !last) return;
      pointers[ev.pointerId] = [ev.clientX, ev.clientY];
      var ids = Object.keys(pointers);
      if (ids.length === 2) {
        var a = pointers[ids[0]], b = pointers[ids[1]], d = Math.hypot(a[0] - b[0], a[1] - b[1]);
        if (spread > 0) state.zoom = Math.max(0.35, Math.min(4, state.zoom * d / spread));
        spread = d; redraw(); return;
      }
      var dx = ev.clientX - last[0], dy = ev.clientY - last[1], e0 = state.scene.camera.elevation;
      last = [ev.clientX, ev.clientY];
      state.az -= dx * 0.45;
      state.el = Math.max(-85 - e0, Math.min(85 - e0, state.el + dy * 0.35));
      redraw();
    });
    function lift(ev) { delete pointers[ev.pointerId]; spread = 0; last = null; }
    canvas.addEventListener("pointerup", lift);
    canvas.addEventListener("pointercancel", lift);
    stage.addEventListener("pointerleave", function () { state.active = false; });
    canvas.addEventListener("wheel", function (ev) {
      if (!state.active) return;
      ev.preventDefault();
      state.zoom = Math.max(0.35, Math.min(4, state.zoom * Math.exp(-ev.deltaY * 0.0015)));
      redraw();
    }, { passive: false });
    canvas.addEventListener("dblclick", function () { resetView(); });
    canvas.addEventListener("keydown", function (ev) {
      var k = ev.key, step = ev.shiftKey ? 15 : 5;
      if (k === "ArrowLeft") state.az += step;
      else if (k === "ArrowRight") state.az -= step;
      else if (k === "ArrowUp") state.el += step;
      else if (k === "ArrowDown") state.el -= step;
      else if (k === "+" || k === "=") state.zoom = Math.min(4, state.zoom * 1.15);
      else if (k === "-") state.zoom = Math.max(0.35, state.zoom / 1.15);
      else if (k === "r" || k === "0") { resetView(); return; }
      else return;
      ev.preventDefault(); redraw();
    });

    function timeText() {
      var t = state.scene.t;
      return t ? t[state.frame].toFixed(2) + " s" : (state.frame + 1) + "/" + state.scene.frames.length;
    }

    function setFrame(i) {
      state.frame = Math.max(0, Math.min(state.scene.frames.length - 1, i | 0));
      if (slider) slider.value = String(state.frame);
      if (clock) clock.textContent = timeText();
      build(); redraw();
    }

    function tick(start, from) {  // plays on from the frame ``from``, shown at ``start`` [ms]
      return function (now) {
        if (!state.playing) return;
        var n = state.scene.frames.length, t = state.scene.t, i = state.frame;
        var elapsed = (now - start) / 1000;
        if (t) { while (i < n - 1 && t[i + 1] - t[from] <= elapsed) i++; }
        else i = Math.max(i, Math.min(n - 1, from + Math.floor(elapsed * 30)));  // 30 a second
        if (i !== state.frame) setFrame(i);
        if (i >= n - 1) { playing(false); return; }
        state.raf = requestAnimationFrame(tick(start, from));
      };
    }

    function playing(on) {
      state.playing = on;
      play.innerHTML = icon(on ? "pause" : "play");
      play.title = on ? "Pause" : "Play";
      play.setAttribute("aria-label", play.title);
      if (!on) { cancelAnimationFrame(state.raf); return; }
      if (state.frame >= state.scene.frames.length - 1) setFrame(0);
      state.raf = requestAnimationFrame(tick(performance.now(), state.frame));
    }

    function chrome() {
      var s = state.scene;
      canvas.setAttribute("aria-label", "3D view: " + (s.title || "a grasp") +
                          ". Drag or use the arrow keys to turn, plus and minus to zoom.");
      bar.innerHTML = ""; play = slider = clock = null;
      bar.style.display = s.frames.length > 1 ? "" : "none";
      if (s.frames.length > 1) {
        play = button(bar, "play", "Play", function () { playing(!state.playing); });
        slider = el("input", "", bar);
        slider.type = "range"; slider.min = "0"; slider.max = String(s.frames.length - 1);
        slider.value = String(state.frame);
        slider.setAttribute("aria-label", "Time");
        slider.addEventListener("input", function () { playing(false); setFrame(+slider.value); });
        clock = el("span", "", bar, timeText());
      }
      legend.innerHTML = "";
      legend.style.display = options.bare || options.legend === false ? "none" : "";
      (s.legend || []).forEach(function (item) {
        var span = el("span", "", legend), swatch = el("i", item.kind, span);
        if (item.kind === "ring") swatch.style.borderColor = item.color;
        else swatch.style.background = item.color;
        span.appendChild(document.createTextNode(item.label));
      });
    }

    function update(next, keepView) {
      var b = bounds(next), old = state.fit, still = false;
      if (state.playing) playing(false);
      state.scene = next;
      state.frame = Math.min(state.frame, next.frames.length - 1);
      state.gates = next.gates || {};
      if (keepView && old && state.dist) {
        // the camera stays while the new scene fits in its view and fills most of it
        state.fit = { center: old.center, radius: Math.max(old.radius, b.radius), points: b.points };
        var cam = next.camera, need = fit(direction(cam.azimuth, cam.elevation), axes()[2], state.aspect);
        still = need <= state.dist && need >= 0.8 * state.dist;
      }
      if (!still) { state.fit = b; state.dist = 0; }
      if (!keepView) { state.az = 0; state.el = 0; state.zoom = 1; }
      chrome(); build(); resize(); redraw();
    }

    function setGates(gates) { state.gates = gates; build(); redraw(); }

    if (window.ResizeObserver) new ResizeObserver(resize).observe(stage);
    else window.addEventListener("resize", resize);
    if (window.matchMedia) {
      var mq = window.matchMedia("(prefers-color-scheme: dark)");
      if (mq.addEventListener) mq.addEventListener("change", redraw);
    }
    new MutationObserver(redraw).observe(document.body, { attributes: true });

    update(scene, false);
    return { update: update, setGates: setGates, setFrame: setFrame, resetView: resetView,
             png: png, picture: picture, redraw: redraw };
  }

  window.VMCScene = { mount: mount };
})();
