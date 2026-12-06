"""Turn the final report and the pilot proposal into PDFs.

    python pipelines/build_report_pdf.py

Converts docs/final_report.md and docs/pilot_pitch.md to print-styled HTML, then prints
each to PDF with a headless Chrome or Edge (Chrome DevTools protocol, with page numbers).
Set ROADGUARD_BROWSER to the browser's .exe if it is not in the usual place.

The Markdown converter covers only what these two documents use: headings, paragraphs,
bold, italics, inline code, links, nested bullet and numbered lists, pipe tables, images,
fenced code, horizontal rules and raw HTML lines. No extra packages are needed.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from roadguard.config import REPO_ROOT

DOCS = REPO_ROOT / "docs"
DOCUMENTS = {"final_report": "RoadGuard AI: final research report",
             "pilot_pitch": "RoadGuard AI: pilot proposal"}
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            "/usr/bin/google-chrome", "/usr/bin/chromium", "/opt/pw-browsers/chromium",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]

CSS = """
@page { size: A4; margin: 16mm 16mm 18mm 16mm; }
body { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 10pt;
       line-height: 1.45; color: #191919; }
h1 { font-size: 20pt; line-height: 1.2; margin: 0 0 6pt; color: #0e3d7e; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; color: #0e3d7e; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 0 0 7pt; }
ul, ol { margin: 0 0 7pt; padding-left: 18pt; }
li { margin: 0 0 3pt; }
li > ul, li > ol { margin: 3pt 0 0; }
hr { border: 0; border-top: 1px solid #d5dae0; margin: 12pt 0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt;
       background: #f2f4f7; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f2f4f7; padding: 6pt 8pt; border-radius: 3pt; font-size: 8.8pt;
      break-inside: avoid; white-space: pre-wrap; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 9pt; font-size: 8.6pt;
        break-inside: avoid; }
th, td { border-bottom: 1px solid #e1e5ea; padding: 3pt 5pt; text-align: left;
         vertical-align: top; }
th { background: #eef3fa; color: #0e3d7e; font-weight: 600; }
img { max-width: 100%; break-inside: avoid; }
figure { margin: 6pt 0 10pt; text-align: center; break-inside: avoid; }
figure img { max-height: 125mm; }
figcaption { font-size: 8.5pt; color: #666; margin-top: 2pt; }
p.pair { display: flex; gap: 4pt; break-inside: avoid; }
p.pair img { width: 49.5%; object-fit: contain; }
a { color: #1b64be; text-decoration: none; }
strong { font-weight: 650; }
"""

FOOTER = ('<div style="font-size:7.5pt;color:#888;width:100%;padding:0 16mm;'
          'display:flex;justify-content:space-between;font-family:Arial,sans-serif">'
          '<span>{title}</span><span><span class="pageNumber"></span> / '
          '<span class="totalPages"></span></span></div>')


def inline(text: str) -> str:
    """Escape HTML, then apply code, links, bold, italics and bare URLs."""
    codes: list[str] = []

    def keep_code(m: re.Match) -> str:
        codes.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", keep_code, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"(?<![\"=>])(https?://[^\s<)]+[^\s<).,;])", r'<a href="\1">\1</a>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"<em>\1</em>", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], text)


def resolve(src: str, base: Path) -> str:
    if re.match(r"^[a-z]+://", src):
        return src
    return (base / src).resolve().as_uri()


def raw_html(line: str, base: Path) -> str:
    return re.sub(r'src="([^"]+)"', lambda m: f'src="{resolve(m.group(1), base)}"', line)


def cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def to_html(md: str, base: Path) -> str:
    out: list[str] = []
    para: list[str] = []
    stack: list[tuple[int, str]] = []  # open lists: (indent, "ul" or "ol")
    lines = md.splitlines()

    def flush_para() -> None:
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
            para.clear()

    def close_lists(to_indent: int = -1) -> None:
        while stack and stack[-1][0] > to_indent:
            out.append(f"</li></{stack.pop()[1]}>")

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        item = re.match(r"^( *)([*-]|\d+\.) (.*)$", line)
        if stripped.startswith("```"):
            flush_para()
            close_lists()
            body = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                body.append(html.escape(lines[i]))
                i += 1
            out.append("<pre><code>" + "\n".join(body) + "</code></pre>")
        elif not stripped:
            flush_para()
            nxt = next((ln for ln in lines[i + 1:] if ln.strip()), "")
            if not re.match(r"^ *([*-]|\d+\.) ", nxt):
                close_lists()
        elif stripped == "---":
            flush_para()
            close_lists()
            out.append("<hr>")
        elif m := re.match(r"^(#{1,6}) (.*)$", line):
            flush_para()
            close_lists()
            n = len(m.group(1))
            out.append(f"<h{n}>{inline(m.group(2))}</h{n}>")
        elif stripped.startswith("<"):
            flush_para()
            close_lists()
            out.append(raw_html(stripped, base))
        elif m := re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", stripped):
            flush_para()
            close_lists()
            alt = html.escape(m.group(1))
            out.append(f'<figure><img src="{resolve(m.group(2), base)}" alt="{alt}">'
                       f"<figcaption>{alt}</figcaption></figure>")
        elif stripped.startswith("|") and i + 1 < len(lines) and re.match(
                r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            flush_para()
            close_lists()
            head = "".join(f"<th>{inline(c)}</th>" for c in cells(line))
            body_rows = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                body_rows.append("<tr>" + "".join(f"<td>{inline(c)}</td>"
                                                  for c in cells(lines[i])) + "</tr>")
                i += 1
            out.append(f"<table><thead><tr>{head}</tr></thead><tbody>"
                       + "".join(body_rows) + "</tbody></table>")
            continue
        elif item:
            flush_para()
            indent, kind = len(item.group(1)), "ol" if item.group(2)[0].isdigit() else "ul"
            if stack and indent > stack[-1][0]:
                out.append(f"<{kind}><li>")
                stack.append((indent, kind))
            else:
                close_lists(indent)
                if stack and stack[-1][0] == indent and stack[-1][1] != kind:
                    close_lists(indent - 1)
                if stack and stack[-1][0] == indent:
                    out.append("</li><li>")
                else:
                    out.append(f"<{kind}><li>")
                    stack.append((indent, kind))
            text = [item.group(3)]
            while (i + 1 < len(lines) and lines[i + 1].strip()
                   and len(lines[i + 1]) - len(lines[i + 1].lstrip()) > indent
                   and not re.match(r"^ *([*-]|\d+\.) ", lines[i + 1])):
                i += 1
                text.append(lines[i].strip())
            out.append(inline(" ".join(text)))
        else:
            para.append(stripped)
        i += 1
    flush_para()
    close_lists()
    return "\n".join(out)


def page(title: str, body: str) -> str:
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head>"
            f"<body>{body}</body></html>")


def browser() -> str:
    for path in [os.environ.get("ROADGUARD_BROWSER", ""), *BROWSERS]:
        if path and Path(path).exists():
            return path
    raise SystemExit("No Chrome or Edge found; set ROADGUARD_BROWSER to its .exe path.")


async def print_pdfs(jobs: list[tuple[Path, Path, str]], port: int = 9334) -> None:
    import websockets

    profile = tempfile.mkdtemp(prefix="roadguard-pdf-")
    proc = subprocess.Popen([browser(), "--headless=new", "--disable-gpu",
                             f"--user-data-dir={profile}", f"--remote-debugging-port={port}",
                             "--no-first-run", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ws_url = None
        for _ in range(100):
            try:
                tabs = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/json"))
                ws_url = next(t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        if ws_url is None:
            raise SystemExit("The browser did not start its DevTools endpoint.")
        async with websockets.connect(ws_url, max_size=256 * 2**20) as ws:
            counter = 0

            async def call(method: str, **params):
                nonlocal counter
                counter += 1
                await ws.send(json.dumps({"id": counter, "method": method, "params": params}))
                while True:
                    msg = json.loads(await ws.recv())
                    if msg.get("id") == counter:
                        if "error" in msg:
                            raise RuntimeError(f"{method}: {msg['error']}")
                        return msg["result"]

            for html_path, pdf_path, title in jobs:
                await call("Page.navigate", url=html_path.resolve().as_uri())
                for _ in range(100):
                    state = await call("Runtime.evaluate", expression=(
                        "document.readyState === 'complete' && "
                        "[...document.images].every(i => i.complete)"))
                    if state["result"].get("value"):
                        break
                    await asyncio.sleep(0.2)
                result = await call("Page.printToPDF", printBackground=True,
                                    preferCSSPageSize=True, displayHeaderFooter=True,
                                    headerTemplate="<div></div>",
                                    footerTemplate=FOOTER.format(title=html.escape(title)))
                pdf_path.write_bytes(base64.b64decode(result["data"]))
                print("wrote", pdf_path)
    finally:
        proc.terminate()


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser().parse_args(argv)
    work = Path(tempfile.mkdtemp(prefix="roadguard-html-"))
    jobs = []
    for name, title in DOCUMENTS.items():
        md = (DOCS / f"{name}.md").read_text(encoding="utf-8")
        html_path = work / f"{name}.html"
        html_path.write_text(page(title, to_html(md, DOCS)), encoding="utf-8")
        jobs.append((html_path, DOCS / f"{name}.pdf", title))
    asyncio.run(print_pdfs(jobs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
