"""The small Markdown converter used to print the final report and pilot proposal."""

from pathlib import Path

from pipelines.build_report_pdf import inline, to_html


def test_inline_formatting_keeps_code_literal():
    out = inline("**bold** and *italic* with `a*b*c` and [link](https://x.org)")
    assert "<strong>bold</strong>" in out and "<em>italic</em>" in out
    assert "<code>a*b*c</code>" in out
    assert '<a href="https://x.org">link</a>' in out


def test_inline_escapes_html_and_links_bare_urls():
    out = inline("a < b & https://doi.org/10.1/x.")
    assert "a &lt; b &amp;" in out
    assert '<a href="https://doi.org/10.1/x">https://doi.org/10.1/x</a>.' in out


def test_blocks_tables_lists_and_images(tmp_path: Path):
    md = "\n".join([
        "# Title", "", "Para one", "continues.", "",
        "| a | b |", "|---|---|", "| 1 | **2** |", "",
        "* top", "  * nested", "    continued", "* second", "",
        "1. first", "2. second", "",
        "![A figure](fig.png)", "", "---", "", "```", "x < 1", "```"])
    out = to_html(md, tmp_path)
    assert "<h1>Title</h1>" in out
    assert "<p>Para one continues.</p>" in out
    assert "<th>a</th>" in out and "<td><strong>2</strong></td>" in out
    assert out.count("<ul>") == 2 and "nested continued" in out
    assert out.count("<ol>") == 1
    assert (tmp_path / "fig.png").resolve().as_uri() in out
    assert "<figcaption>A figure</figcaption>" in out
    assert "<hr>" in out and "<pre><code>x &lt; 1</code></pre>" in out
    assert out.count("<ul>") == out.count("</ul>") and out.count("<li>") == out.count("</li>")
