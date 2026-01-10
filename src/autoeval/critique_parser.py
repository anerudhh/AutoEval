
import re
from typing import Dict, List


_SECTION_TITLES = [
    "Issues",
    "Missing details",
    "Risky/possibly false claims",
    "Rewrite instructions",
]


def _extract_section(text: str, title: str) -> str:
    """
    Extract content under a section title until the next numbered section or end.
    Accepts variants like:
    "1) Issues:" or "1. Issues:" or "Issues:"
    """
    # Find the start of the section
    pattern_start = re.compile(
        rf"(^|\n)\s*(\d+\s*[\)\.]\s*)?{re.escape(title)}\s*:\s*\n",
        re.IGNORECASE,
    )
    m = pattern_start.search(text)
    if not m:
        return ""

    start_idx = m.end()

    # End at next section (2) / (3) / (4) or end of text
    pattern_end = re.compile(r"(^|\n)\s*\d+\s*[\)\.]\s*[A-Za-z].*:\s*\n")
    m2 = pattern_end.search(text, start_idx)
    end_idx = m2.start() if m2 else len(text)

    return text[start_idx:end_idx].strip()


def _bullets(block: str) -> List[str]:
    if not block:
        return []
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    out = []
    for ln in lines:
        # strip leading bullet markers like '-', '*', '•'
        ln = re.sub(r"^[-*•]\s*", "", ln).strip()
        if ln:
            out.append(ln)
    return out


def parse_critique(critique_text: str) -> Dict[str, List[str]]:
    sections = {}
    for title in _SECTION_TITLES:
        block = _extract_section(critique_text, title)
        sections[title] = _bullets(block)
    return {
        "issues": sections["Issues"],
        "missing_details": sections["Missing details"],
        "risky_claims": sections["Risky/possibly false claims"],
        "rewrite_instructions": sections["Rewrite instructions"],
    }
