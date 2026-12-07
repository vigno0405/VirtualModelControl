"""The API reference and its search, under the names scripts use.

Classes and functions show the name a script calls them by (``vmc.grasp.compile``, not
``virtualmodelcontrol.grasp.template.compile``), in the pages, in tooltips and in the search.
When the build ends, the search index is tuned so that the pages about a word come first: a
page's own title counts as its title, not the titles of its sections; ``keywords`` in the front
matter of a page count too; classes and functions come before methods, and parameters are left
to the pages that document them.
"""

from __future__ import annotations

import ast
import inspect
import json
from functools import cache
from importlib import import_module
from pathlib import Path
from typing import Any

from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx_immaterial.apidoc import object_description_options

LIBRARY = "virtualmodelcontrol"
GENERATED = "api/generated/"
FIRST, LAST, REST = 1, 2, 3  # the theme's priorities: +5, -5 and, as any other number, 0


@cache
def public(name: str) -> str:
    """The shortest name of an object of the library, from ``vmc`` or its robot's module."""
    module, rest = _split(name)
    parts = module.split(".")[1:]
    if not rest:
        return ".".join(["vmc", *parts])
    if parts[:1] == ["robots"] and len(parts) == 2:  # from virtualmodelcontrol.robots import ...
        return ".".join([parts[1], *rest])
    found = getattr(import_module(module), rest[0], None)
    for n in range(len(parts) + 1):
        space: Any = import_module(LIBRARY)
        for part in parts[:n]:
            space = getattr(space, part, None)
        if found is not None and getattr(space, rest[0], None) is found:
            return ".".join(["vmc", *parts[:n], *rest])
    return name


def _split(name: str) -> tuple[str, list[str]]:
    """The module of a full name, and what follows it."""
    parts = name.split(".")
    for n in range(len(parts), 0, -1):
        try:
            return import_module(".".join(parts[:n])).__name__, parts[n:]
        except ModuleNotFoundError:
            continue
    raise ValueError(f"{name!r} is in no module")


def _signature(app: Sphinx, what: str, name: str, obj: Any, options: Any, args: Any, returns: Any):
    """Signatures of dataclasses without their private fields, with ``...`` for a factory."""
    if not args or "<factory>" not in args:
        return None
    tree = ast.parse(f"def f{args.replace('<factory>', '...')}: pass").body[0].args
    while tree.args and tree.args[-1].arg.startswith("_"):
        del tree.args[-1], tree.defaults[-1]
    return f"({ast.unparse(tree)})", returns


def _describe(app: Sphinx, domain: str, objtype: str, content: nodes.Element) -> None:
    """Put the public prefix before the name of a class or function."""
    if domain != "py" or content.parent is None:
        return
    for sig in content.parent.findall(addnodes.desc_signature):
        module, name = sig.get("module"), sig.get("fullname")
        if sig.parent is content.parent and module and name and "." not in name:
            prefix = public(f"{module}.{name}").removesuffix(name)
            if not prefix.startswith(LIBRARY):
                at = next(i for i, n in enumerate(sig) if isinstance(n, addnodes.desc_name))
                sig.insert(at, addnodes.desc_addname(prefix, prefix))


def _tooltip(env: Any, options: Any, base_title: str, synopsis: str | None) -> str:
    title = public(base_title) if base_title.startswith(LIBRARY) else base_title
    return f"{title}: {synopsis}" if synopsis else title


def _overrides(name: str) -> bool:
    """True for a method or attribute that a base class of the library documents already."""
    module, rest = _split(name)
    owner = getattr(import_module(module), rest[0])
    return inspect.isclass(owner) and any(
        rest[-1] in vars(base) for base in owner.__mro__[1:] if base.__module__.startswith(LIBRARY)
    )


def _objects(index: dict[str, Any]) -> dict[str, list[Any]]:
    """The index's objects under their public names, each with its priority."""
    tuned: dict[str, list[Any]] = {}
    for prefix, entries in index["objects"].items():
        for doc, kind, _, anchor, last, synopsis in entries:
            full = f"{prefix}.{last}" if prefix else last
            objtype = index["objtypes"][str(kind)]
            if objtype == "py:parameter" or not full.startswith(LIBRARY):
                continue
            name = public(full)
            if objtype == "py:module":
                priority = LAST
            elif objtype in ("py:class", "py:function"):
                # exported by a package, or by a robot's module
                short = name.count(".") < full.count(".")
                priority = FIRST if short else REST
            elif objtype != "py:data" and _overrides(full):
                continue
            else:
                priority = LAST
            anchor = {0: full, 1: f"{objtype.partition(':')[2]}-{full}"}.get(anchor, anchor)
            head, _, tail = name.rpartition(".")
            tuned.setdefault(head, []).append([doc, kind, priority, anchor, tail, synopsis])
    return tuned


def _tune(app: Sphinx, error: Exception | None) -> None:
    path = Path(app.outdir, "searchindex.js")
    if error is not None or app.builder.name != "html" or not path.is_file():
        return
    head, _, body = path.read_text(encoding="utf-8").partition("(")
    index = json.loads(body.rstrip().removesuffix(";").removesuffix(")"))
    index["objects"] = _objects(index)

    docs = {app.builder.get_target_uri(name): name for name in app.env.all_docs}
    lang = app.builder.indexer.lang
    titles: dict[str, set[int]] = {}
    moved = set()  # pages that only forward to another one
    for i, url in enumerate(index["docurls"]):
        name = docs.get(url, "")
        meta = app.env.metadata.get(name, {})
        if "orphan" in meta:
            moved.add(i)
        elif name.startswith(GENERATED):  # found by its objects; listed after the other pages
            index["titles"][i] = public(name.removeprefix(GENERATED))
        else:
            for word in lang.split(f"{index['titles'][i]} {meta.get('keywords', '')}"):
                titles.setdefault(lang.stem(word.lower()), set()).add(i)

    # Words of section titles count as words of the text. A page is listed for a word once, in
    # its title or in its text: the theme's search drops pages listed twice.
    terms: dict[str, set[int]] = {}
    for old in (index["terms"], index["titleterms"]):
        for word, found in old.items():
            terms.setdefault(word, set()).update(found if isinstance(found, list) else [found])
    for words in (terms, titles):
        for word in [w for w in words if len(w) == 2]:  # "ROS" is kept as "ro", looked up as "ros"
            words.setdefault(f"{word}s", set()).update(words[word])
    index["titleterms"] = {w: sorted(found) for w, found in titles.items()}
    text = {w: sorted(found - titles.get(w, set()) - moved) for w, found in terms.items()}
    index["terms"] = {w: found for w, found in text.items() if found}
    out = json.dumps(index, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    path.write_text(f"{head}({out})", encoding="utf-8")


def setup(app: Sphinx) -> dict[str, bool]:
    object_description_options.format_object_description_tooltip = _tooltip
    app.connect("autodoc-process-signature", _signature)
    app.connect("object-description-transform", _describe)
    app.connect("build-finished", _tune)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
