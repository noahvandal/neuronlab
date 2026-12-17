"""Build prudence-of-the-flesh.pdf from README.md (Markdown with GitHub-style $math$), using headless Chrome,
and the web version of the paper served by GitHub Pages from docs/prudence-of-the-flesh/.

    uv run --with markdown --with latex2mathml python experiments/prudence-of-the-flesh/build_pdf.py          # PDF and site
    uv run --with markdown --with latex2mathml python experiments/prudence-of-the-flesh/build_pdf.py out.pdf  # PDF only

Math is converted to MathML here, so the PDF needs no network and no TeX install. Images are embedded from figures/,
and relative links point at the repository on GitHub.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import latex2mathml.converter
import markdown

HERE = Path(__file__).parent
SRC, OUT = HERE / "README.md", HERE / "prudence-of-the-flesh.pdf"
GH = "https://github.com/noahvandal/neuronlab/blob/main/experiments/prudence-of-the-flesh/"
SITE = HERE.parent.parent / "docs" / "prudence-of-the-flesh"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: Letter; margin: 0.8in 0.85in; }
body { font-family: Charter, 'Iowan Old Style', Georgia, serif; font-size: 10.5pt; line-height: 1.5; color: #1a1a1a; }
h1 { font-size: 22pt; line-height: 1.2; margin: 0 0 4pt; text-align: center; letter-spacing: -0.2pt; }
.subtitle { text-align: center; font-size: 13pt; font-style: italic; color: #333; margin: 0 0 12pt; }
.byline { text-align: center; font-size: 10pt; color: #555; margin: 0 0 16pt; }
.byline p { text-align: center; margin: 0 0 3pt; }
.byline strong { color: #222; font-size: 11pt; }
.abstract { margin: 0 0.35in 14pt; padding: 10pt 16pt 4pt; background: #f6f5f1; border-top: 1.5px solid #888; border-bottom: 1.5px solid #888; font-size: 9.3pt; line-height: 1.45; }
.abstract h2 { font-size: 9.5pt; text-transform: uppercase; letter-spacing: 1.5pt; text-align: center; margin: 0 0 6pt; }
.keyfindings { break-inside: avoid; break-after: page; margin: 0 0.35in 16pt; padding: 8pt 16pt 2pt; border: 1px solid #c9c4b5; border-radius: 4px; font-size: 9.3pt; line-height: 1.45; }
.keyfindings h2 { font-size: 9.5pt; text-transform: uppercase; letter-spacing: 1.5pt; margin: 0 0 4pt; }
.keyfindings ul { padding-left: 16pt; margin: 0 0 6pt; }
.draftnote { font-size: 8.8pt; color: #666; text-align: center; margin: 0 0 10pt; }
.draftnote p { text-align: center; }
.box { margin: 10pt 0 14pt; padding: 8pt 14pt 2pt; background: #f3f6f9; border-left: 3px solid #6f8fb3; font-size: 9.8pt; }
.box h3 { margin-top: 0; }
h2 { font-size: 14pt; margin: 22pt 0 6pt; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt; break-after: avoid; }
p { margin: 0 0 8pt; text-align: justify; hyphens: auto; }
blockquote { margin: 8pt 0; padding: 4pt 12pt; border-left: 2px solid #ccc; color: #444; font-style: italic; }
img { display: block; width: 100%; margin: 12pt 0 4pt; break-inside: avoid; }
p:has(img) { break-inside: avoid; break-after: avoid; margin-bottom: 0; }
p:has(img) + p { font-size: 9pt; color: #444; line-height: 1.42; margin: 0 0 14pt; padding: 0 4pt 6pt; border-bottom: 0.5px solid #ddd; text-align: left; }
table { border-collapse: collapse; width: 100%; font-family: -apple-system, Helvetica, sans-serif; font-size: 8.6pt; margin: 6pt 0 10pt; break-inside: avoid; }
th, td { border-bottom: 1px solid #ddd; padding: 3pt 6pt; text-align: left; vertical-align: top; }
th { border-bottom: 1.5px solid #888; }
code, pre { font-family: Menlo, monospace; font-size: 8.4pt; }
pre { background: #f4f4f2; padding: 6pt 8pt; border-radius: 4px; white-space: pre-wrap; }
a { color: #1f5fae; text-decoration: none; }
ol li { font-size: 9.6pt; margin-bottom: 2pt; }
ul li { margin-bottom: 3pt; }
math { font-size: 1.05em; }
math[display="block"] { margin: 8pt 0 10pt; }
"""

# Screen-only additions for the web version: a centred reading column, scaled up for a browser.
WEB_CSS = """
@media screen {
  html { background: #fbfaf7; }
  body { max-width: 50rem; margin: 0 auto; padding: 1.5rem 1.25rem 4rem; font-size: 17px; }
  .topbar { display: flex; flex-wrap: wrap; gap: 0.4rem 1.2rem; justify-content: center; font-family: -apple-system, Helvetica, sans-serif;
            font-size: 14px; padding: 0.6rem 0 1.4rem; margin-bottom: 1.6rem; border-bottom: 1px solid #e3e0d8; }
  .abstract, .keyfindings { margin-left: 0; margin-right: 0; }
  table { display: block; overflow-x: auto; }
  .mathblock { display: block; overflow-x: auto; overflow-y: hidden; }
  p:has(img) + p { font-size: 0.86em; }
}
@media screen and (max-width: 600px) { body { font-size: 16px; } p { text-align: left; } }
"""


def math_to_mathml(md: str) -> tuple[str, dict[str, str]]:
    """Swap $$display$$ and $inline$ math for placeholders holding MathML, leaving \\$ as a literal dollar sign."""
    store: dict[str, str] = {}

    def keep(tex: str, display: bool) -> str:
        key = f"MATHPLACEHOLDER{len(store)}X"
        mathml = latex2mathml.converter.convert(tex.strip(), display="block" if display else "inline")
        # Norm and absolute-value bars: keep them at text height and tight against their contents.
        mathml = re.sub(r'<mo(?: stretchy="false")?>(&#x02016;|&#x0007C;)</mo>', r'<mo stretchy="false" lspace="0" rspace="0">\1</mo>', mathml)
        # Display equations scroll sideways on narrow screens instead of widening the page.
        store[key] = f'<span class="mathblock">{mathml}</span>' if display else mathml
        return key

    md = re.sub(r"\$\$(.+?)\$\$", lambda m: keep(m.group(1), True), md, flags=re.S)
    md = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$", lambda m: keep(m.group(1), False), md)
    return md.replace(r"\$", "&#36;"), store


def to_html(md: str, web: bool = False) -> str:
    if not web:  # the PDF is printed from a temporary file, so images need absolute paths; the site copies figures/ alongside
        md = re.sub(r"!\[([^\]]*)\]\((?!https?:)([^)]+)\)", lambda m: f"![{m.group(1)}]({(HERE / m.group(2)).resolve().as_uri()})", md)
    md = re.sub(r"(?<!!)\[([^\]]*)\]\((?!https?:|#|file:)([^)]+)\)", lambda m: f"[{m.group(1)}]({GH}{m.group(2)})", md)
    md, store = math_to_mathml(md)
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists", "toc", "md_in_html"])
    for key, mathml in store.items():
        body = body.replace(key, mathml)
    head = "<meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>The Prudence of the Flesh</title>"
    if not web:
        return f"<!doctype html><html><head>{head}<style>{CSS}</style></head><body>{body}</body></html>"
    head += "<meta name='description' content=\"Raising a model's VirtueBench score does not predict better counsel.\">"
    bar = (f"<nav class='topbar'><a href='{OUT.name}'>Download PDF</a>"
           f"<a href='{GH.replace('/blob/', '/tree/')}'>Code and data on GitHub</a><a href='#reproducing'>Reproduce the results</a></nav>")
    return f"<!doctype html><html lang='en'><head>{head}<style>{CSS}{WEB_CSS}</style></head><body>{bar}{body}</body></html>"


def build_site() -> None:
    """Write the web version, its figures and a copy of the PDF to docs/ for GitHub Pages."""
    SITE.mkdir(parents=True, exist_ok=True)
    (SITE / "index.html").write_text(to_html(SRC.read_text(), web=True))
    shutil.copytree(HERE / "figures", SITE / "figures", dirs_exist_ok=True)
    shutil.copy2(OUT, SITE / OUT.name)
    (SITE.parent / ".nojekyll").touch()
    (SITE.parent / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>neuronlab</title>"
        "<meta http-equiv='refresh' content='0; url=prudence-of-the-flesh/'>"
        "<a href='prudence-of-the-flesh/'>The Prudence of the Flesh</a>")


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "paper.html"
        page.write_text(to_html(SRC.read_text()))
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                        f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True)
    print("wrote", out)
    if len(sys.argv) == 1:
        build_site()
        print("wrote", SITE)
