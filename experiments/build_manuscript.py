"""Compile the self-contained paper with its original figure files."""
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "manuscript" / "main.tex"


def figure_files():
    text = SOURCE.read_text(encoding="utf-8")
    return re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{(figures/[^}]+)\}", text)


def main():
    if not shutil.which("pdflatex"):
        raise SystemExit("Install pdfLaTeX (TeX Live or MiKTeX) to rebuild the manuscript.")
    work = ROOT / "output" / "paper"
    (work / "figures").mkdir(parents=True, exist_ok=True)
    for path in (SOURCE, SOURCE.with_name("iclr2027_conference.sty")):
        shutil.copyfile(path, work / path.name)
    for name in figure_files():
        shutil.copyfile(ROOT / name, work / name)
    # References and the bibliography are inline. The second and third passes
    # resolve cross-references and stabilize page numbers.
    for _ in range(3):
        subprocess.run(
            ["pdflatex", "-no-shell-escape", "-interaction=nonstopmode",
             "-halt-on-error", "main.tex"],
            cwd=work, check=True,
        )
    log = (work / "main.log").read_text(errors="replace")
    if "undefined references" in log or "undefined citations" in log:
        raise SystemExit(f"Unresolved references. Check {work / 'main.log'}")
    print(work / "main.pdf")


if __name__ == "__main__":
    main()
