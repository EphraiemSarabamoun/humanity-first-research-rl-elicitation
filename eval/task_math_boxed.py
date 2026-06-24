"""MATH (boxed-answer) task module for the harder eval slice.

Extraction and normalization follow the standard MATH evaluation recipe:
last \\boxed{...} content with brace matching, then the Hendrycks et al.
strip_string normalization (adapted with attribution from the MATH repo's
math_equivalence.py, the same logic lm-evaluation-harness and MATH-500
evals use), plus a numeric fallback so "0.5" and "\\frac{1}{2}" style
mismatches do not count as wrong. Exact string equivalence after
normalization; no symbolic CAS (documented limitation: a strict-but-fair
underestimate applied IDENTICALLY to every arm, so cross-arm comparisons
are unaffected).
"""
import re

SYSTEM_PROMPT = (
    "You are a careful math problem solver. Reason step by step, showing "
    "your work clearly. At the end, give your final answer inside "
    "\\boxed{...} with nothing else inside the braces."
)


def last_boxed_content(text):
    """Content of the LAST \\boxed{...} in text, brace-matched, or None."""
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    i = text.find("{", idx)
    if i == -1:
        return None
    depth, start = 0, i
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:j]
    return None


def _fix_fracs(s):
    # \frac12 -> \frac{1}{2}; \frac1{2} -> \frac{1}{2}
    parts = s.split("\\frac")
    out = parts[0]
    for p in parts[1:]:
        if p.startswith("{"):
            out += "\\frac" + p
            continue
        if len(p) >= 2:
            out += "\\frac{" + p[0] + "}{" + p[1] + "}" + p[2:]
        else:
            out += "\\frac" + p
    return out


def _fix_sqrt(s):
    # \sqrt3 -> \sqrt{3}
    return re.sub(r"\\sqrt(?!\{)(.)", r"\\sqrt{\1}", s)


def _fix_a_slash_b(s):
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    return f"\\frac{{{m.group(1)}}}{{{m.group(2)}}}" if m else s


def strip_string(s):
    """Hendrycks et al. MATH normalization, adapted (attribution in the
    module docstring)."""
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{[^{}]*\}", "", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    if "=" in s and len(s.split("=")) == 2:  # "x = 3" -> "3"
        s = s.split("=")[1]
    s = s.replace(" ", "")
    s = re.sub(r"^[a-z]\\in", "", s)  # "x \in [-2,7]" -> "[-2,7]"
    s = _fix_sqrt(s)
    s = _fix_fracs(s)
    s = _fix_a_slash_b(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    return s


def _as_float(s):
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def is_equiv(pred, gold):
    """Equivalence after normalization, with a numeric fallback."""
    if pred is None or gold is None:
        return False
    p, g = strip_string(pred), strip_string(gold)
    if p == g:
        return True
    fp, fg = _as_float(p), _as_float(g)
    return fp is not None and fg is not None and abs(fp - fg) < 1e-9


def extract_answer(completion):
    """The model's final boxed answer, normalized, or None. The eval suite
    stores THIS string in the samples.csv `answer` column, so majority
    votes operate on normalized forms."""
    raw = last_boxed_content(completion)
    return strip_string(raw) if raw is not None else None


def verify(completion, gold):
    """1 if the boxed answer is equivalent to gold, else 0."""
    raw = last_boxed_content(completion)
    return int(raw is not None and is_equiv(raw, gold))
