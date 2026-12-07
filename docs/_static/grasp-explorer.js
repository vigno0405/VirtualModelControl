/* The grasp explorer (grasp-explorer.md). Every number comes from window.GRASP_EXPLORER,
   computed by the library when the documentation was built (docs/scripts/grasp_explorer_data.py);
   this script picks them and draws them, with the 3D viewer of vmc.viz.grasp_scene. */
(function () {
  "use strict";
  var D = window.GRASP_EXPLORER, root = document.getElementById("gx");
  if (!root || !D) return;

  var OBJECT_NAMES = { sphere: "ball", cylinder: "can", disk: "disk", box: "box" };
  var ACROSS = { sphere: "diameter", cylinder: "diameter", disk: "diameter", box: "thickness" };
  var FAMILY_NAMES = {
    precision_pad: "precision, pads",
    power_pad: "power, pads",
    power_palm_abducted: "power, palm, thumb around",
    power_palm_adducted: "power, palm, thumb aside"
  };
  var GROUPS = {  // the groups the view draws, and how the phase chart draws them
    contact: { label: "contact", color: D.hand.colors.contact, dash: "" },
    shape: { label: "shape", color: D.hand.colors.posture, dash: "" },
    thumb: { label: "thumb", color: D.hand.colors.posture, dash: "5 3" },
    posture: { label: "posture", color: D.hand.colors.posture, dash: "1.5 2.5" }
  };

  // ---------------------------------------------------------------- the page's elements
  function el(tag, cls, parent, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function field(parent, label, hint) {
    var f = el("div", "gx-field", parent), head = el("div", "gx-label", f);
    el("span", "", head, label);
    var out = el("output", "", head);
    if (hint) f.title = hint;
    return { box: f, out: out };
  }

  root.innerHTML = "";
  var top = el("div", "gx-top", root), controls = el("div", "gx-controls", top);
  var viewBox = el("div", "gx-view", top);
  var verdict = el("p", "gx-verdict", root);
  var cards = el("div", "gx-cards", root);

  var fFamily = field(controls, "Family", "The kind of grasp: what pushes against the fingers");
  var family = el("select", "", fFamily.box);
  family.setAttribute("aria-label", "Family");
  Object.keys(D.families).forEach(function (name) {
    var o = el("option", "", family, FAMILY_NAMES[name] || name); o.value = name;
  });
  var fFingers = field(controls, "Fingers (VF2)", "The fingers that press against VF1");
  var fingers = el("select", "", fFingers.box);
  fingers.setAttribute("aria-label", "Fingers");
  var fObject = field(controls, "Object");
  var objects = el("div", "gx-segments", fObject.box);
  objects.setAttribute("role", "radiogroup");
  objects.setAttribute("aria-label", "Object");
  var objectButtons = {};
  Object.keys(D.objects).forEach(function (kind) {
    var b = el("button", "", objects, OBJECT_NAMES[kind]);
    b.type = "button"; b.setAttribute("role", "radio"); b.dataset.kind = kind;
    objectButtons[kind] = b;
  });
  function slider(label, n, hint) {
    var f = field(controls, label, hint), s = el("input", "", f.box);
    s.type = "range"; s.min = "0"; s.max = String(n - 1); s.step = "1";
    s.setAttribute("aria-label", label);
    return { input: s, out: f.out, label: f.box.querySelector(".gx-label span") };
  }
  var size = slider("Size", D.sizes.length, "The diameter of a ball, a can or a disk, or the thickness of a box");
  var mass = slider("Mass", D.masses.length, "The object's mass: it sets how hard the fingers squeeze");
  var phase = slider("Phase z", D.steps, "Along z the template shapes the hand, closes it, and holds");

  var view = null, mounted = false, viewHolder = el("div", "", viewBox);
  var note = el("div", "gx-note", viewBox);

  var forcesCard = el("section", "gx-card", cards);
  el("h3", "", forcesCard, "Forces");
  el("p", "gx-help", forcesCard,
     "What each pressing site pushes with once it touches, and how far inside the object its spring rests.");
  var forces = el("div", "gx-forces", forcesCard);

  var phaseCard = el("section", "gx-card", cards);
  el("h3", "", phaseCard, "Phases");
  el("p", "gx-help", phaseCard, "Each group of springs fades in and out with its gate along z.");
  var chart = el("div", "gx-chart", phaseCard);

  var taxCard = el("section", "gx-card gx-wide", cards);
  el("h3", "", taxCard, "In the taxonomy");
  el("p", "gx-help", taxCard,
     "The 17 cells of Feix et al. (2016). Colored: this family; grey: the others; hatched: no template; circled: this grasp.");
  var matrix = el("div", "gx-matrix", taxCard);
  var typeLine = el("p", "gx-type", taxCard);

  var codeCard = el("section", "gx-card gx-wide", cards);
  el("h3", "", codeCard, "In Python");
  el("p", "gx-help", codeCard, "The call that builds this template, with hand = adapt.hand_map().");
  var code = el("pre", "gx-code", codeCard);

  // ---------------------------------------------------------------- the state, in the URL
  var state = { f: "precision_pad", v: 1, o: "sphere", s: 3, m: 4, z: 100 };
  function most(f) {  // the VF2 with the most fingers, which compile takes when it can
    var options = D.families[f].vf2, best = 0;
    options.forEach(function (v, i) { if (v.length > options[best].length) best = i; });
    return best;
  }
  function readHash() {
    var h = (location.hash || "").replace(/^#/, ""), fingers = null;
    h.split("&").forEach(function (kv) {
      var p = kv.split("="), k = p[0], v = decodeURIComponent(p[1] || "");
      if (k === "family" && D.families[v]) state.f = v;
      else if (k === "fingers") fingers = v;
      else if (k === "object" && D.objects[v]) state.o = v;
      else if (k === "size" && D.sizes.indexOf(+v) >= 0) state.s = D.sizes.indexOf(+v);
      else if (k === "mass" && D.masses.indexOf(+v) >= 0) state.m = D.masses.indexOf(+v);
      else if (k === "z" && isFinite(+v)) state.z = Math.max(0, Math.min(D.steps - 1, Math.round(+v * (D.steps - 1))));
    });
    var options = D.families[state.f].vf2.map(function (v) { return v.join("-"); });
    state.v = fingers !== null && options.indexOf(fingers) >= 0 ? options.indexOf(fingers) :
              Math.min(state.v, options.length - 1);
  }
  var hashTimer = 0;
  function writeHash() {  // once the controls rest: browsers throttle frequent history calls
    clearTimeout(hashTimer);
    hashTimer = setTimeout(function () {
      var vf2 = D.families[state.f].vf2[state.v];
      var h = "family=" + state.f + "&fingers=" + vf2.join("-") + "&object=" + state.o +
              "&size=" + D.sizes[state.s] + "&mass=" + D.masses[state.m] +
              "&z=" + (state.z / (D.steps - 1)).toFixed(2);
      if (history.replaceState) history.replaceState(null, "", "#" + h);
    }, 250);
  }

  // ---------------------------------------------------------------- vectors
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function mul(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function unit(a) { var l = Math.hypot(a[0], a[1], a[2]); return l > 1e-9 ? mul(a, 1 / l) : [0, 0, 1]; }

  // ---------------------------------------------------------------- what to show
  function key() {
    var vf2 = D.families[state.f].vf2[state.v];
    return state.f + "/" + vf2.join("-");
  }
  function gatesAt(z) {
    var g = {}, gates = D.families[state.f].gates;
    Object.keys(gates).forEach(function (k) { g[k] = gates[k][z]; });
    return g;
  }
  function nearest(opt) {  // the nearest size the hand holds, or -1
    var held = opt.range[state.o], best = -1, gap = 1e9;
    held.forEach(function (s) {
      var i = D.sizes.indexOf(s), d = Math.abs(i - state.s);
      if (d < gap) { gap = d; best = i; }
    });
    return best;
  }

  function sceneOf(opt, st) {
    var H = D.hand, F = D.families[state.f], A = opt.allocation;
    var springs = st.s.map(function (ends, k) {
      var site = opt.sites[k], d = A.rests[site][state.m];
      if (d === null) return ends;  // too heavy: the rest stays where it was
      var n = unit(sub(ends[0], ends[1]));  // outward, from the rest to the pad
      return [ends[0], add(ends[1], mul(n, d - A.rest0[site]))];
    });
    return {
      v: 1,
      title: F.kind + " " + F.opposition + ", " + opt.sites.length + " contacts",
      radius: H.radius,
      digits: H.digits.map(function (name, k) {
        return { name: name, role: opt.roles[k], color: H.roles[opt.roles[k]] };
      }),
      palm: Object.assign({}, H.palm, { color: F.palm ? H.palmVF1 : H.color }),
      wrist: H.wrist,
      object: { mesh: D.objects[state.o], transform: st.o, color: H.object, type: D.objects[state.o] },
      meshes: D.meshes,
      springs: opt.sites.map(function (site) {
        return { site: site, digit: site.split(".")[0], group: "contact" };
      }),
      rings: opt.rings,
      gates: gatesAt(state.z),
      frames: [{ digits: st.d, springs: springs }],
      colors: H.colors,
      camera: { front: H.camera.front, side: H.camera.side, up: H.camera.up,
                azimuth: F.camera[0], elevation: F.camera[1] },
      legend: opt.legend
    };
  }

  // ---------------------------------------------------------------- the cards
  function svg(tag, attrs, parent) {
    var e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    Object.keys(attrs).forEach(function (k) { e.setAttribute(k, attrs[k]); });
    if (parent) parent.appendChild(e);
    return e;
  }

  function drawChart() {
    var F = D.families[state.f], W = 330, H = 150, L = 8, R = 52, T = 18, B = 24;
    chart.innerHTML = "";
    var s = svg("svg", { viewBox: "0 0 " + W + " " + H, role: "img",
                         "aria-label": "Gates of the spring groups along the phase z" }, chart);
    function x(z) { return L + z * (W - L - R); }
    function y(g) { return T + (1 - g) * (H - T - B); }
    F.phases.forEach(function (p, i) {
      svg("rect", { x: x(p.z[0]), y: T - 2, width: x(p.z[1]) - x(p.z[0]), height: H - T - B + 4,
                    class: "gx-band" + (i % 2 ? " gx-odd" : "") }, s);
      var t = svg("text", { x: (x(p.z[0]) + x(p.z[1])) / 2, y: 11, class: "gx-small", "text-anchor": "middle" }, s);
      t.textContent = p.name;
    });
    var ends = [];
    Object.keys(GROUPS).forEach(function (g) {
      if (!F.gates[g]) return;
      var vals = F.gates[g], d = "";
      vals.forEach(function (v, i) { d += (i ? "L" : "M") + x(i / (vals.length - 1)).toFixed(1) + "," + y(v).toFixed(1); });
      svg("path", { d: d, fill: "none", stroke: GROUPS[g].color, "stroke-width": 2.2,
                    "stroke-dasharray": GROUPS[g].dash }, s);
      ends.push([g, y(vals[vals.length - 1])]);
    });
    ends.sort(function (a, b) { return a[1] - b[1]; });
    var lastY = -1e9;
    ends.forEach(function (e) {  // names at the right, kept apart
      var yy = Math.max(e[1] + 3, lastY + 11);
      lastY = yy;
      var t = svg("text", { x: W - R + 6, y: yy, class: "gx-small" }, s);
      t.textContent = GROUPS[e[0]].label;
    });
    var t0 = svg("text", { x: x(0), y: H - 6, class: "gx-small gx-axis" }, s); t0.textContent = "z = 0";
    var t1 = svg("text", { x: x(1), y: H - 6, class: "gx-small gx-axis", "text-anchor": "end" }, s); t1.textContent = "1";
    var z = state.z / (D.steps - 1);
    svg("line", { x1: x(z), x2: x(z), y1: T - 4, y2: H - B + 4, class: "gx-marker" }, s);
  }

  function drawMatrix() {
    var T = D.taxonomy, F = state.f, tnum = currentType();
    matrix.innerHTML = "";
    var table = el("table", "", matrix), head = el("tr", "", el("thead", "", table));
    el("th", "", head);
    var groups = [];
    T.columns.forEach(function (c, i) {
      var k = c[0] + " " + c[1];
      if (!groups.length || groups[groups.length - 1].k !== k) groups.push({ k: k, n: 0, first: i });
      groups[groups.length - 1].n++;
    });
    groups.forEach(function (g) {
      var th = el("th", "gx-group", head, g.k); th.colSpan = g.n;
    });
    var head2 = el("tr", "", table.tHead);
    el("th", "", head2);
    T.columns.forEach(function (c) { el("th", "gx-col", head2, c[2]); });
    var body = el("tbody", "", table);
    T.rows.forEach(function (row, r) {
      var tr = el("tr", "", body);
      el("th", "gx-row", tr, row === "abducted" ? "thumb abducted" : "thumb adducted");
      T.columns.forEach(function (c, ci) {
        var td = el("td", "", tr), cell = null;
        T.cells.forEach(function (x) { if (x.column === ci && x.row === r) cell = x; });
        if (!cell) { td.className = "gx-empty"; return; }
        td.className = cell.family === F ? "gx-this" : cell.family ? "gx-other" : "gx-none";
        if (cell.family === F) td.style.background = tint(D.families[F].color, 0.5);
        td.title = cell.types.map(function (n) { return n + " " + T.names[n]; }).join("\n");
        cell.types.forEach(function (n) {
          var b = el("span", n === tnum ? "gx-pick" : "", td, String(n));
          if (n === tnum) b.setAttribute("aria-label", "this grasp, " + T.names[n]);
        });
      });
    });
    var F_ = D.families[F];
    typeLine.textContent = tnum ? T.names[tnum] + " (" + tnum + "): " + F_.kind + " grasp, " +
      F_.opposition + " opposition, thumb " + F_.thumb + ", VF2 " + columnOf() : "";
  }

  function tint(hex, a) {
    var h = hex.replace("#", "");
    return "rgba(" + [0, 2, 4].map(function (i) { return parseInt(h.slice(i, i + 2), 16); }).join(",") +
           "," + a + ")";
  }

  function columnOf() {
    var n = { index: 2, middle: 3, ring: 4, pinky: 5 }, v = D.families[state.f].vf2[state.v].map(function (f) { return n[f]; });
    return v.length === 1 ? String(v[0]) : v[0] + "-" + v[v.length - 1];
  }

  function currentType() {
    var opt = D.options[key()], i = D.states[key() + "/" + state.o + "/" + D.sizes[state.s]];
    if (i && i.t) return i.t;
    var j = nearest(opt);
    var st = j >= 0 ? D.states[key() + "/" + state.o + "/" + D.sizes[j]] : null;
    return st ? st.t : null;
  }

  function drawForces(opt) {
    var A = opt.allocation, m = state.m, rows = {}, gate = gatesAt(state.z).contact;
    forces.innerHTML = "";
    var table = el("table", "", forces), head = el("tr", "", el("thead", "", table));
    ["site", "force", "rest"].forEach(function (h, i) { el("th", i ? "gx-num" : "", head, h); });
    var body = el("tbody", "", table);
    opt.sites.forEach(function (site) {
      var tr = el("tr", "", body), d = A.rests[site][m];
      el("td", "", tr, site.replace(".", " "));
      el("td", "gx-num", tr, A.forces[site][m].toFixed(2) + " N");
      el("td", "gx-num", tr, d === null ? "–" : (-d).toFixed(1) + " mm");
    });
    var foot = el("p", "gx-help", forces);
    foot.textContent = "λ = " + A.lambda[m].toFixed(2) + " N: each virtual finger squeezes the " +
      "weight over μ = " + D.mu + "." + (gate < 1 ? " At this z the contact springs act at " +
      Math.round(100 * gate) + "\u00a0%." : "");
    if (A.errors[m]) {
      var warn = el("p", "gx-warn", forces);
      warn.textContent = "Too heavy for this grasp: " + A.errors[m] + ". F may rise to the hand's limit, " +
        D.forceLimit + " N.";
    }
  }

  function drawCode() {
    var vf2 = D.families[state.f].vf2[state.v], pad = "\n                  ";
    code.textContent = 'vmc.grasp.compile("' + state.f + '", hand,' + pad +
      '{"primitive": ' + D.primitives[state.o][state.s] + ', "mass": ' + D.masses[state.m] / 1000 + "}," + pad +
      'vf2=["' + vf2.join('", "') + '"])';
  }

  // ---------------------------------------------------------------- everything at once
  function render(keepView) {
    var F = D.families[state.f], opt = D.options[key()], sizeMm = D.sizes[state.s];
    family.value = state.f;
    fingers.innerHTML = "";
    F.vf2.forEach(function (v, i) {
      var o = el("option", "", fingers, v.join(", ")); o.value = String(i);
    });
    fingers.value = String(state.v);
    Object.keys(objectButtons).forEach(function (k) {
      objectButtons[k].setAttribute("aria-checked", String(k === state.o));
    });
    size.input.value = String(state.s); mass.input.value = String(state.m); phase.input.value = String(state.z);
    size.label.textContent = "Size, " + ACROSS[state.o];
    size.out.textContent = sizeMm + " mm";
    mass.out.textContent = D.masses[state.m] + " g";
    var z = state.z / (D.steps - 1), ph = F.phases.filter(function (p) { return z <= p.z[1] + 1e-9; })[0];
    phase.out.textContent = z.toFixed(2) + (ph ? ", " + ph.name : "");

    var here = D.states[key() + "/" + state.o + "/" + sizeMm], shown = here, j = state.s;
    var held = opt.range[state.o], name = OBJECT_NAMES[state.o];
    var span = held.length ? held[0] + " to " + held[held.length - 1] + " mm" : "";
    var who = F.palm ? "the palm against " + F.vf2[state.v].join(", ") +
              (F.thumb === "abducted" ? " and the thumb" : ", the thumb aside") :
              "the thumb against " + F.vf2[state.v].join(", ");
    if (!here || here.x) {
      j = nearest(opt);
      shown = j >= 0 ? D.states[key() + "/" + state.o + "/" + D.sizes[j]] : null;
      verdict.className = "gx-verdict gx-no";
      verdict.textContent = shown ? "ADAPT cannot hold a " + sizeMm + " mm " + name +
        " this way; it holds " + span + ". Shown: " + D.sizes[j] + " mm." :
        "ADAPT holds no " + name + " this way, whatever its size.";
      note.textContent = shown ? "cannot hold " + sizeMm + " mm; shown at " + D.sizes[j] + " mm" :
        "holds no " + name + " this way";
      viewBox.classList.add("gx-dim");
    } else {
      verdict.className = "gx-verdict gx-yes";
      verdict.textContent = "ADAPT holds this " + sizeMm + " mm " + name + " with " +
        who + ". This way it holds " + span + ".";
      note.textContent = "";
      viewBox.classList.remove("gx-dim");
    }
    viewBox.classList.toggle("gx-blank", !shown);
    if (shown && window.VMCScene) {
      var scene = sceneOf(opt, shown);
      if (view) view.update(scene, keepView);
      else if (!mounted) { view = window.VMCScene.mount(viewHolder, scene); mounted = true; }
    }
    drawForces(opt);
    drawChart();
    drawMatrix();
    drawCode();
    writeHash();
  }

  family.addEventListener("change", function () {
    state.f = family.value; state.v = most(state.f); render(false);
  });
  fingers.addEventListener("change", function () { state.v = +fingers.value; render(true); });
  Object.keys(objectButtons).forEach(function (k) {
    objectButtons[k].addEventListener("click", function () { state.o = k; render(true); });
  });
  size.input.addEventListener("input", function () { state.s = +size.input.value; render(true); });
  mass.input.addEventListener("input", function () { state.m = +mass.input.value; render(true); });
  phase.input.addEventListener("input", function () {
    state.z = +phase.input.value;
    var z = state.z / (D.steps - 1), F = D.families[state.f];
    var ph = F.phases.filter(function (p) { return z <= p.z[1] + 1e-9; })[0];
    phase.out.textContent = z.toFixed(2) + (ph ? ", " + ph.name : "");
    if (view) view.setGates(gatesAt(state.z));
    drawForces(D.options[key()]);
    drawChart();
    writeHash();
  });

  window.addEventListener("hashchange", function () { readHash(); render(false); });
  readHash();
  viewHolder.style.height = "380px";
  render(false);
})();
