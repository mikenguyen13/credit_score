"""Convert chosen chapters into runnable notebooks for Colab and molab.

For each chapter listed in CHAPTERS (or given on the command line) this writes

    book/notebooks/<stem>.ipynb   Jupyter notebook, opened by "Open in Colab"
    book/notebooks/<stem>.py      marimo notebook, opened by "Open in molab"

The pipeline is

    quarto convert chapters/<stem>.qmd       -> .ipynb (no outputs)
    clean up Quarto-only markup, prepend a setup cell
    marimo convert notebooks/<stem>.ipynb    -> .py
    prepend PEP 723 script metadata so molab installs the dependencies

The setup cell makes the chapter code run outside the repository: it fetches
book/code/creditutils.py from GitHub into ./code (the chapters import it with
sys.path.insert(0, "../code")), and on Colab it pip-installs the packages that
Colab does not ship. The UCI datasets are downloaded by creditutils on first
use, into ./data.

Run from book/ with the book's virtual environment active (quarto and marimo
on PATH):

    python scripts/make_notebooks.py                     # every chapter in CHAPTERS
    python scripts/make_notebooks.py 07-logistic-scorecard

The launch badges in the chapters point at the copies on the main branch, so
commit and push book/notebooks/ after regenerating.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # book/
CHAPTERS_DIR = ROOT / "chapters"
OUT_DIR = ROOT / "notebooks"
REPO = "mikenguyen13/credit_score"
BRANCH = "main"

# Chapter stem -> packages to install where they are missing. The first group
# is what the chapter imports; Colab already ships most of them, so pip only
# fetches the rest. Keep in step with the chapter's import lines.
COMMON = ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "requests", "xlrd"]
CHAPTERS: dict[str, list[str]] = {
    "07-logistic-scorecard": COMMON + [
        "statsmodels", "optbinning", "dask[dataframe]", "pyspark", "mlflow",
        "onnx", "onnxruntime", "skl2onnx",
    ],
    "14-neural-networks": COMMON + [
        "torch", "pytorch-tabnet", "xgboost", "onnx", "onnxruntime",
        "fastapi", "pydantic", "joblib",
    ],
}

SETUP_SOURCE = '''\
# Notebook setup: run this cell first (Colab, molab, or a local Jupyter).
# The chapter code imports the book's helper module from ../code; outside the
# repository we fetch it from GitHub into ./code and put that on sys.path.
# The UCI datasets download on first use into ./data.
import importlib.util, os, subprocess, sys, urllib.request

PACKAGES = {packages!r}
if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=False)

if not os.path.exists("../code/creditutils.py"):
    os.makedirs("code", exist_ok=True)
    if not os.path.exists("code/creditutils.py"):
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/{repo}/{branch}/book/code/creditutils.py",
            "code/creditutils.py",
        )
    sys.path.insert(0, "code")
'''

INTRO_MD = """\
# {title}

This notebook is generated from the chapter source of
*Credit Scoring: Theory, Methods, and Practice*
([read the chapter online]({url})). The prose is kept so the code reads in
context; cross-references such as `@sec-...` and Quarto callouts point to the
online book. Run the setup cell first.
"""

SHORTCODE_RE = re.compile(r"^\s*\{\{<\s*launch\b.*?>\}\}\s*$\n?", re.M)
HEADING_ATTR_RE = re.compile(r"^(#{1,6} .*?)\s*\{[^{}]*\}\s*$", re.M)


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def chapter_title(qmd: Path) -> str:
    text = qmd.read_text(encoding="utf-8")
    if text.startswith("---"):
        text = text.split("\n---", 1)[-1]  # skip the YAML front matter
    for line in text.splitlines():
        if line.startswith("# "):
            return HEADING_ATTR_RE.sub(r"\1", line)[2:].strip()
    return qmd.stem


def drop_html_only(src: str) -> str:
    """Remove ::: {.content-visible when-format="html"} divs (browser-only
    widgets such as quarto-live cells), keeping nested divs balanced."""
    out, depth, skip_at = [], 0, None
    for line in src.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith(":::"):
            opening = stripped.strip(":").strip() != ""
            if opening:
                depth += 1
                if skip_at is None and "content-visible" in stripped and 'when-format="html' in stripped:
                    skip_at = depth
                    continue
            else:
                closing_depth = depth
                depth -= 1
                if skip_at is not None and closing_depth == skip_at:
                    skip_at = None
                    continue
        if skip_at is None:
            out.append(line)
    return "".join(out)


def clean_markdown(src: str) -> str:
    src = drop_html_only(src)
    src = SHORTCODE_RE.sub("", src)
    src = HEADING_ATTR_RE.sub(r"\1", src)
    return src


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code_cell(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


def postprocess_ipynb(path: Path, stem: str, packages: list[str]) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = []
    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown":
            text = clean_markdown("".join(cell["source"]))
            # Drop the YAML front matter cell and the chapter title (re-added below).
            if text.lstrip().startswith("---") and "execute:" in text:
                continue
            text = re.sub(r"^# .*\n?", "", text, count=1) if text.startswith("# ") else text
            if not text.strip():
                continue
            cell["source"] = text.splitlines(keepends=True)
        cells.append(cell)
    url = f"https://mikenguyen13.github.io/credit_score/chapters/{stem}.html"
    title = chapter_title(CHAPTERS_DIR / f"{stem}.qmd")
    head = [
        md_cell(INTRO_MD.format(title=title, url=url)),
        code_cell(SETUP_SOURCE.format(packages=packages, repo=REPO, branch=BRANCH)),
    ]
    nb["cells"] = head + cells
    nb.setdefault("metadata", {})["kernelspec"] = {
        "name": "python3", "display_name": "Python 3", "language": "python"}
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def add_pep723(path: Path, packages: list[str]) -> None:
    deps = sorted(set(packages) | {"marimo"})
    header = "# /// script\n# requires-python = \">=3.11\"\n# dependencies = [\n"
    header += "".join(f'#     "{d}",\n' for d in deps)
    header += "# ]\n# ///\n"
    text = path.read_text(encoding="utf-8")
    if not text.startswith("# /// script"):
        path.write_text(header + text, encoding="utf-8")


def convert(stem: str) -> None:
    qmd = CHAPTERS_DIR / f"{stem}.qmd"
    if not qmd.exists():
        raise SystemExit(f"no such chapter: {qmd}")
    packages = CHAPTERS.get(stem, COMMON)
    OUT_DIR.mkdir(exist_ok=True)
    ipynb = OUT_DIR / f"{stem}.ipynb"
    marimo_py = OUT_DIR / f"{stem}.py"

    run(["quarto", "convert", str(qmd.relative_to(ROOT)), "--output",
         str(ipynb.relative_to(ROOT))])
    postprocess_ipynb(ipynb, stem, packages)

    marimo = shutil.which("marimo") or "marimo"
    run([marimo, "convert", str(ipynb.relative_to(ROOT)), "-o",
         str(marimo_py.relative_to(ROOT))])
    add_pep723(marimo_py, packages)
    print(f"wrote {ipynb.relative_to(ROOT)} and {marimo_py.relative_to(ROOT)}")


def main(argv: list[str]) -> None:
    stems = [Path(a).stem for a in argv] or list(CHAPTERS)
    for stem in stems:
        convert(stem)


if __name__ == "__main__":
    main(sys.argv[1:])
