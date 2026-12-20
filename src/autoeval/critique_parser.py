
import re
from typing import Dict, List, Literal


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


# ---------------------------------------------------------------------------
# Loop-control helpers (used by the LangGraph critique-refine-verify loop)
# ---------------------------------------------------------------------------

Verdict = Literal["pass", "fail", "unknown"]

_VERDICT_RE = re.compile(r"VERDICT\s*[:\-]\s*\**\s*(PASS|FAIL)\b", re.IGNORECASE)

_NONE_LIKE = {
    "none", "n/a", "na", "nothing", "no issues", "no issues found",
    "nothing to report", "no missing details", "no risky claims",
    "no changes needed", "no changes", "-",
}


def parse_verdict(verification_text: str) -> Verdict:
    """
    Extract the verifier's verdict. The last "VERDICT: PASS|FAIL" wins.
    Anything unparseable is "unknown", which the loop treats as not passing.
    """
    matches = _VERDICT_RE.findall(verification_text or "")
    if not matches:
        return "unknown"
    return "pass" if matches[-1].upper() == "PASS" else "fail"


def _is_none_like(bullet: str) -> bool:
    return bullet.strip().strip(".").strip().lower() in _NONE_LIKE


def is_clean_critique(structured: Dict[str, List[str]]) -> bool:
    """
    True when the critic explicitly reported nothing to fix: at least one
    bullet was parsed and every bullet is a "None"-style placeholder.
    An unparseable critique (no bullets at all) is NOT clean.
    """
    bullets = [b for items in structured.values() for b in items]
    return bool(bullets) and all(_is_none_like(b) for b in bullets)
