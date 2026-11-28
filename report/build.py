"""Compile report/report.tex to report/report.pdf with pdflatex (two passes for references).

    python report/build.py        (or: make report)

Without a LaTeX installation, prints how to build it on Overleaf instead and exits successfully.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent


def main() -> int:
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        print("pdflatex not found. Install a LaTeX distribution (MiKTeX, TeX Live), or upload the report/ "
              "folder to Overleaf and compile report.tex there.")
        return 0
    for _ in range(2):
        result = subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=REPORT_DIR)
        if result.returncode != 0:
            print(f"pdflatex failed; see {REPORT_DIR / 'report.log'}")
            return result.returncode
    print(f"Built {REPORT_DIR / 'report.pdf'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
