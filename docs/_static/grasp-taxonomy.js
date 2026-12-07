/* The taxonomy's board (grasp-taxonomy.md): the layout of Fig. 4 of Feix et al. (2016), with the
   template that stands for each grasp type. Every number comes from window.GRASP_TAXONOMY,
   computed by the library when the documentation was built (docs/scripts/grasp_explorer_data.py);
   the 3D viewer of vmc.viz.grasp_scene draws the pictures and the large view. */
(function () {
  "use strict";
  var D = window.GRASP_TAXONOMY, root = document.getElementById("gt");
  if (!root || !D || !window.VMCScene) return;

  var PIXELS = 220;  // of a picture's side
  var FAMILIES = {
    power_palm_abducted: "power palm, thumb around",
    power_palm_adducted: "power palm, thumb aside",
    power_pad: "power pad",
    precision_pad: "precision pad"
  };
  var OBJECTS = {
    sphere: function (s) { return "a ball " + s + "\u00a0mm across"; },
    cylinder: function (s) { return "a can " + s + "\u00a0mm across"; },
    disk: function (s) { return "a disk " + s + "\u00a0mm across"; },
    box: function (s) { return "a box " + s + "\u00a0mm thick"; }
  };
  var SIDE = "Side opposition: the object is held against the side of a finger, and the templates " +
             "press with the pads and the palm only.";
  var WITHOUT = {  // why a type has no template
    19: "The study never saw it. A power pad template with four fingers stands for the extension type (18).",
    22: "The thumb, half adducted, presses partly with its side against the pads of the stretched fingers."
  };
  var NOTES = {
    15: "The same template as the adducted thumb (4): a hook differs by its task, carrying, not by its object.",
    18: "The taxonomy draws something flat between the thumb and the stretched fingers. ADAPT holds nothing flat " +
        "with four fingers this way, so the object is a can."
  };

  function el(tag, cls, parent, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function tint(hex, a) {
    var h = hex.replace("#", "");
    return "rgba(" + [0, 2, 4].map(function (i) { return parseInt(h.slice(i, i + 2), 16); }).join(",") +
           "," + a + ")";
  }
  function capital(s) { return s.charAt(0).toUpperCase() + s.slice(1); }
  function list(names) {
    return names.length < 2 ? names.join("") : names.slice(0, -1).join(", ") + " and " + names[names.length - 1];
  }

  function sceneOf(n) {
    var t = D.types[n], H = D.hand;
    return {
      v: 1,
      title: n + " " + t.name,
      radius: H.radius,
      digits: H.digits.map(function (name, k) {
        return { name: name, role: t.roles[k], color: H.roles[t.roles[k]] };
      }),
      palm: Object.assign({}, H.palm, { color: t.palm ? H.palmVF1 : H.color }),
      wrist: H.wrist,
      object: { mesh: t.mesh, transform: t.o, color: H.object, type: t.mesh },
      meshes: D.meshes,
      springs: t.sites.map(function (site) {
        return { site: site, digit: site.split(".")[0], group: "contact" };
      }),
      rings: t.rings,
      gates: t.gates,
      frames: [{ digits: t.d, springs: t.s }],
      colors: H.colors,
      camera: { front: H.camera.front, side: H.camera.side, up: H.camera.up,
                azimuth: t.camera[0], elevation: t.camera[1] },
      legend: t.legend
    };
  }

  // ---------------------------------------------------------------- the board
  root.innerHTML = "";
  var legend = el("div", "gt-legend", root);
  Object.keys(FAMILIES).forEach(function (name) {
    var item = el("span", "", legend);
    el("i", "", item).style.background = D.colors[name];
    item.appendChild(document.createTextNode(FAMILIES[name]));
  });
  var none = el("span", "", legend);
  el("i", "gt-hatch", none);
  none.appendChild(document.createTextNode("no template"));

  var scroll = el("div", "gt-scroll", root), board = el("div", "gt-board", scroll);
  var L = D.layout, tiles = {}, order = [];
  var wide = L.columns.map(function (c, i) {  // pictures side by side in each column
    var most = Math.max.apply(null, L.cells.map(function (x) { return x.column === i ? x.types.length : 0; }));
    return most > 3 ? 2 : 1;
  });
  board.style.gridTemplateColumns = "1.3em " + wide.map(function (w) { return "minmax(0, " + w + "fr)"; }).join(" ");
  function place(e, row, column, span) {
    e.style.gridRow = String(row);
    e.style.gridColumn = column + 2 + " / span " + (span || 1);
    return e;
  }
  function heads(row, cls, key, label) {  // a header over each run of columns with the same key
    var start = 0;
    L.columns.forEach(function (c, i) {
      if (i + 1 < L.columns.length && key(L.columns[i + 1]) === key(c)) return;
      place(el("div", "gt-head " + cls, board, label(c)), row, start, i + 1 - start);
      start = i + 1;
    });
  }
  heads(1, "gt-type", function (c) { return c[0]; }, function (c) { return capital(c[0]); });
  heads(2, "gt-opposition", function (c) { return c[0] + c[1]; }, function (c) { return c[1]; });
  L.columns.forEach(function (c, i) { place(el("div", "gt-head gt-vf2", board, c[2]), 3, i); });
  L.rows.forEach(function (thumb, r) {
    var h = el("div", "gt-thumb", board);
    el("span", "", h, "thumb " + thumb);
    h.style.gridRow = String(4 + r); h.style.gridColumn = "1";
  });
  L.columns.forEach(function (c, i) {
    L.rows.forEach(function (thumb, r) {
      var cell = L.cells.filter(function (x) { return x.column === i && x.row === r; })[0];
      var box = place(el("div", "gt-cell", board), 4 + r, i);
      if (!cell) { box.classList.add("gt-empty"); return; }
      box.style.gridTemplateColumns = "repeat(" + wide[i] + ", minmax(0, 1fr))";
      cell.types.forEach(function (n) {
        var t = D.types[n], b = el("button", "gt-tile", box), frame = el("span", "gt-frame", b);
        b.type = "button";
        b.setAttribute("aria-label", n + " " + t.name + (t.family ? "" : ", no template"));
        if (t.family) {
          frame.style.background = tint(D.colors[t.family], 0.14);
          frame.style.borderColor = tint(D.colors[t.family], 0.65);
          el("img", "", frame).alt = "";
        } else frame.classList.add("gt-hatch");
        var name = el("span", "gt-caption", b);
        el("b", "", name, String(n));
        name.appendChild(document.createTextNode(" " + t.name));
        b.addEventListener("click", function () {
          select(n);
          panel.scrollIntoView({ block: "nearest", behavior: "smooth" });
        });
        tiles[n] = b; order.push(n);
      });
    });
  });

  // ---------------------------------------------------------------- the large view
  var panel = el("div", "gt-panel", root), left = el("div", "gt-view", panel), text = el("div", "gt-text", panel);
  var holder = el("div", "", left), blank = el("div", "gt-blank", left, "no template");
  var view = null, mounted = false;
  holder.style.height = "320px";
  text.setAttribute("aria-live", "polite");
  var current = 0;

  function select(n) {
    var t = D.types[n];
    if (current) tiles[current].removeAttribute("aria-current");
    tiles[n].setAttribute("aria-current", "true");
    current = n;
    holder.style.display = t.family ? "" : "none";
    blank.style.display = t.family ? "none" : "";
    if (t.family) {
      if (view) view.update(sceneOf(n), false);
      else if (!mounted) { view = window.VMCScene.mount(holder, sceneOf(n)); mounted = true; }
    }
    text.innerHTML = "";
    var h = el("p", "gt-name", text);
    el("b", "", h, String(n));
    h.appendChild(document.createTextNode(" " + t.name));
    el("p", "gt-place", text, capital(t.place[0]) + ", " + t.place[1] + " opposition, thumb " + t.place[2] +
       ", VF2 " + t.place[3] + ". " + t.share.toFixed(1) + " % of the grasps in the study.");
    if (!t.family) { el("p", "", text, "No template. " + (WITHOUT[n] || SIDE)); return; }
    var fam = el("p", "gt-family", text);
    el("i", "", fam).style.background = D.colors[t.family];
    el("code", "", fam, t.family);
    el("p", "", text, (t.palm ? "The palm" : "The thumb") + " against the " + list(t.vf2) +
       (t.sites.some(function (s) { return s.indexOf("thumb") === 0; }) && t.palm ? ", with the thumb around" : "") +
       ", on " + OBJECTS[t.object[0]](t.object[1]) + ", " + D.mass + "\u00a0g:");
    el("pre", "gt-code", text, 'vmc.grasp.compile(\n  "' + t.family + '", hand,\n  {"primitive": ' + t.primitive +
       ',\n   "mass": ' + D.mass / 1000 + '},\n  vf2=["' + t.vf2.join('", "') + '"])');
    if (NOTES[n]) el("p", "gt-note", text, NOTES[n]);
    if (t.explorer) {
      var a = el("a", "", el("p", "", text), "Open in the explorer");
      a.href = root.dataset.explorer + "#family=" + t.family + "&fingers=" + t.vf2.join("-") + "&object=" +
               t.object[0] + "&size=" + t.object[1] + "&mass=" + D.mass;
    }
  }

  // ---------------------------------------------------------------- the pictures
  var studio = null, stage = el("div", "gt-studio", root), run = 0, dark = null;
  function isDark() {
    var m = getComputedStyle(root).color.match(/[\d.]+/g) || [0, 0, 0];
    return (0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2]) / 255 > 0.55;
  }
  function pictures() {  // one at a time, so that the page stays responsive
    if (dark === isDark()) return;
    dark = isDark();
    var todo = order.filter(function (n) { return D.types[n].family; }), mine = ++run;
    (function next() {
      if (mine !== run || !todo.length) return;
      var n = todo.shift();
      if (studio) studio.update(sceneOf(n), false);
      else {
        stage.style.height = "110px";
        studio = window.VMCScene.mount(stage, sceneOf(n), { bare: true });
        if (!studio) { stage.remove(); return; }
      }
      tiles[n].querySelector("img").src = studio.picture(PIXELS, PIXELS);
      setTimeout(next, 0);
    })();
  }
  new MutationObserver(pictures).observe(document.body, { attributes: true });

  select(+root.dataset.start || 14);
  pictures();
})();
