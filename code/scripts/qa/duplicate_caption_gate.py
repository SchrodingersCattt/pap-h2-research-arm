"""Find captions and table titles declared twice in the manuscript Markdown.

docforge renders a ``Table: <title>`` line as a numbered table caption. If the
paragraph next to it also begins with ``Table S<n>. <title>``, the reader sees the
caption twice. Nothing in the style gate or the reference gate notices, because both
are looking at citations rather than at what the rendered page says.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DRAFTS = ROOT / "manuscripts" / "drafts"

TABLE_DECL = re.compile(r"^Table:\s*(?P<title>.+?)\.?\s*$")
CAPTION_START = re.compile(r"^(?:Table|Figure)\s+S?\d+\.\s*(?P<title>.+?)(?:\.\s|$)")


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def scan(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    problems: list[str] = []
    for index, line in enumerate(lines):
        declaration = TABLE_DECL.match(line.strip())
        if not declaration:
            continue
        title = normalise(declaration.group("title"))
        # look at the paragraph that follows, skipping blanks and the table itself
        cursor = index + 1
        while cursor < len(lines):
            candidate = lines[cursor].strip()
            if not candidate:
                cursor += 1
                continue
            if candidate.startswith("|"):
                cursor += 1
                continue
            match = CAPTION_START.match(candidate)
            if match and normalise(match.group("title")).startswith(title[:40]):
                problems.append(
                    f"{path.name}:{cursor + 1}: the caption '{declaration.group('title')}' "
                    f"is declared again by a paragraph starting "
                    f"'{candidate[:70]}...'"
                )
            break
    return problems


def main() -> int:
    found: list[str] = []
    for path in sorted(DRAFTS.glob("*.md")):
        found += scan(path)
    for item in found:
        print(item)
    print(f"{len(found)} duplicated caption(s)")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
