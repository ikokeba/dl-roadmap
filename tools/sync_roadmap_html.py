"""docs/roadmap.md の内容を docs/roadmap.html に埋め込み直すツール。

ロードマップ本文の正本は docs/roadmap.md です。本文を修正したら、次を実行して HTML 版へ反映します。

    uv run python tools/sync_roadmap_html.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "docs" / "roadmap.md"
HTML_PATH = ROOT / "docs" / "roadmap.html"
OPEN_TAG = '<script type="text/plain" id="md">'
CLOSE_TAG = "</script>"


def main() -> None:
    md = MD_PATH.read_text(encoding="utf-8")
    if CLOSE_TAG in md:
        raise ValueError("roadmap.md に </script> を含めることはできません")
    html = HTML_PATH.read_text(encoding="utf-8")
    start = html.index(OPEN_TAG) + len(OPEN_TAG)
    end = html.index(CLOSE_TAG, start)
    HTML_PATH.write_text(html[:start] + md + html[end:], encoding="utf-8", newline="\n")
    print(f"反映しました: {HTML_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
