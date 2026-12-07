"""House rules of the documentation: code fits the page, and no em dashes anywhere public."""

import importlib.util
import re
from pathlib import Path

import pytest

from virtualmodelcontrol.grasp import taxonomy

ROOT = Path(__file__).parents[1]
PAGES = sorted((ROOT / "docs").rglob("*.md"))
WIDTH = 76  # characters of code that fit the docs' column without scrolling


def visible_code(text):
    """Lines of the code blocks a reader sees (hidden cells excluded)."""
    for block in re.findall(r"```(\{code-cell\} python|python)\n(.*?)```", text, flags=re.S):
        body = block[1]
        if re.match(r":tags: \[.*remove-(cell|input).*\]", body):
            continue
        yield from (line for line in body.splitlines() if not line.startswith(":tags:"))


def test_code_lines_fit_the_page():
    long = [
        f"{page.relative_to(ROOT)}: {line}"
        for page in PAGES
        if "_build" not in page.parts
        for line in visible_code(page.read_text(encoding="utf-8"))
        if len(line) > WIDTH
    ]
    assert not long, "\n".join(long)


def test_no_em_dashes_in_public_text():
    files = [
        *PAGES,
        *ROOT.glob("*.md"),
        *(ROOT / "src").rglob("*.py"),
        *(ROOT / "docs").rglob("*.py"),
    ]
    hits = [
        str(f.relative_to(ROOT))
        for f in files
        if "_build" not in f.parts and "\u2014" in f.read_text(encoding="utf-8")
    ]
    assert not hits, hits


FIGURE_TEXT = re.compile(r"(set_[xyz]?label|set_title|suptitle|\.text|annotate)\(|\b(label|title)=")


def figure_code():
    """Code that draws figures: the pages' cells, the docs' scripts and schematics, and viz."""
    for page in PAGES:
        if "_build" not in page.parts:
            for block in re.findall(
                r"```\{code-cell\} python\n(.*?)```", page.read_text(encoding="utf-8"), re.S
            ):
                yield page, block.splitlines()
    for f in [
        *(ROOT / "docs").rglob("*.py"),
        *(ROOT / "src" / "virtualmodelcontrol" / "viz").rglob("*.py"),
    ]:
        if "_build" not in f.parts:
            yield f, f.read_text(encoding="utf-8").splitlines()


def test_figure_text_renders_in_the_figure_font():
    """Without LaTeX, figures use Computer Modern (cmr10), which lacks ·, °, Δ and the like:
    outside $...$ math, figure text must be ASCII."""
    hits = []
    for f, lines in figure_code():
        for line in lines:
            code = line.split(" # ")[0]
            if FIGURE_TEXT.search(code) and re.search(
                r"[^\x00-\x7f]", re.sub(r"\$[^$]*\$", "", code)
            ):
                hits.append(f"{f.relative_to(ROOT)}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_every_page_opens_with_a_sentence():
    """After its title, a page says in a sentence what it is about, before any heading or code
    (the pages that only include another file excepted; the landing page's is in a grid)."""
    silent = []
    for page in PAGES:
        if "_build" in page.parts or "generated" in page.parts or "schematics" in page.parts:
            continue
        text = page.read_text(encoding="utf-8")
        text = re.sub(r"\A---\n.*?\n---\n+", "", text, flags=re.S)  # the front matter
        if text.startswith("```{include}"):
            continue
        text = re.sub(r"^:{4,}\{grid.*\n(:[\w-]+:.*\n)*\n*", "", text, flags=re.M)
        after = re.split(r"^# .+$", text, maxsplit=1, flags=re.M)
        first = after[1].lstrip("\n").split("\n", 1)[0] if len(after) > 1 else ""
        if not first or first.startswith(("#", "```", ":::", "<", "|")):
            silent.append(str(page.relative_to(ROOT)))
    assert not silent, silent


def test_no_em_dashes_in_scripts_styles_and_data():
    """The same rule for the viewer, the explorer and the data files that ship or are shown."""
    files = [
        *(ROOT / "docs").rglob("*.js"),
        *(ROOT / "docs").rglob("*.css"),
        *(ROOT / "docs").rglob("*.yaml"),
        *(ROOT / "src").rglob("*.js"),
        *(ROOT / "src").rglob("*.yaml"),
    ]
    hits = [
        str(f.relative_to(ROOT))
        for f in files
        if "_build" not in f.parts and "\u2014" in f.read_text(encoding="utf-8")
    ]
    assert files and not hits, hits


def test_the_taxonomy_page_has_a_template_for_every_covered_type():
    """Each picture of grasp-taxonomy.md is a template of its type: ``type_of`` names it back,
    the fixed hook (15) excepted, which shares the adducted thumb's (4)."""
    script = ROOT / "docs" / "scripts" / "grasp_explorer_data.py"
    spec = importlib.util.spec_from_file_location("grasp_explorer_data", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    types = module.board()["types"]
    covered = {n for numbers in taxonomy.FAMILIES.values() for n in numbers}
    assert set(types) == set(taxonomy.TYPES)
    assert {n for n, t in types.items() if "d" in t} == covered == set(module.EXAMPLES)
    named = {n: t["named"] for n, t in types.items() if n in covered}
    assert named == {n: 4 if n == 15 else n for n in covered}


def test_the_reference_shows_the_names_scripts_use():
    pytest.importorskip("sphinx_immaterial")
    spec = importlib.util.spec_from_file_location(
        "reference", ROOT / "docs" / "_ext" / "reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = {
        "mechanisms.components.storage.LinearSpring": "vmc.LinearSpring",
        "grasp.template.compile": "vmc.grasp.compile",
        "grasp.template.Template.forces": "vmc.grasp.Template.forces",
        "grasp.taxonomy.classify": "vmc.grasp.taxonomy.classify",
        "sim.run.run": "vmc.sim.run",
        "robots.adapt.hand": "adapt.hand",
        "grasp.template": "vmc.grasp.template",
        "grasp.fit.EPS": "virtualmodelcontrol.grasp.fit.EPS",  # vmc.grasp.fit is the function
    }
    assert {n: module.public(f"virtualmodelcontrol.{n}") for n in names} == names
