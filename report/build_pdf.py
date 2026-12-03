"""Build report/report.pdf from report/report.md with pandoc and the typst PDF engine.

    python report/build_pdf.py

Needs pandoc (3.x) and typst on PATH (macOS: ``brew install pandoc typst``). The Markdown file is
not changed: a temporary copy gives tall figures a fixed height, and a typst header lets tables
break across pages, turns off typst's own figure numbering (the captions already say
"Figure n.") and left-aligns table cells.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

REPORT_DIR = Path(__file__).resolve().parent
SOURCE = REPORT_DIR / "report.md"
TARGET = REPORT_DIR / "report.pdf"
TALL_RATIO = 0.62  # height / width above which a figure is limited by height, not width
TALL_HEIGHT = "8cm"

TYPST_HEADER = """
#show figure: set block(breakable: true)
#set figure(numbering: none)
#show table: set par(justify: false)
#show table.cell: set align(left)
#show table.cell: set text(size: 9pt)
"""

_IMAGE = re.compile(r"!\[(?P<caption>[^\]]*)\]\((?P<path>[^)\s]+)\)(?!\{)")


def _size_image(match: re.Match) -> str:
    """Add a height attribute to a Markdown image whose file is taller than TALL_RATIO."""
    path = (REPORT_DIR / match["path"]).resolve()
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"figure not found: {path}")
    h, w = img.shape[:2]
    if h / w > TALL_RATIO:
        return f"{match.group(0)}{{height={TALL_HEIGHT}}}"
    return match.group(0)


def main() -> int:
    markdown = _IMAGE.sub(_size_image, SOURCE.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "report.md"
        header = Path(tmp) / "header.typ"
        source.write_text(markdown, encoding="utf-8")
        header.write_text(TYPST_HEADER, encoding="utf-8")
        cmd = [
            "pandoc", str(source), "-o", str(TARGET),
            "--pdf-engine=typst",
            f"--resource-path={REPORT_DIR}",
            f"--include-in-header={header}",
            "-V", "papersize=a4", "-V", "margin-x=2.2cm", "-V", "margin-y=2.2cm",
            "-V", "fontsize=10.5pt",
        ]
        result = subprocess.run(cmd, cwd=REPORT_DIR, check=False)
    if result.returncode == 0:
        print(f"wrote {TARGET}")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
