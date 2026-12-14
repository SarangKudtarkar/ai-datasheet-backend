"""Are the numbers in an answer traceable to tool results, the question or the instructions?

A heuristic: unit prefixes and rounding are allowed. Values the LLM derived itself (such as a
difference) are flagged, and a wrong value that happens to match another number can slip through.
"""
import re

SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)
SCALES = [10.0 ** p for p in (0, 3, -3, 6, -6, 9, -9, 12, -12)]


def normalise(text: str) -> str:
    text = re.sub("[   ]", " ", text)
    text = re.sub("(?<=\\d)\\s*[–—]\\s*(?=-?\\d)", " to ", text)  # ranges
    text = re.sub("[−‐‑–]", "-", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"\s*[×x*]\s*10\s*\^?\s*\{?([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+|-?\d+)\}?",
                  lambda m: "e" + m.group(1).translate(SUPERSCRIPT), text)
    text = re.sub(r"(?<=\d)-(?=\d)", " to ", text)  # "1.62-1.98"
    return re.sub(r"(?m)^\s*\d+[.)]\s", "", text)  # list numbering


def _tolerance(token: str, value: float) -> float:
    """Half of the last digit that was written."""
    mantissa, _, exponent = token.lower().partition("e")
    decimals = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return 0.51 * 10.0 ** (int(exponent or 0) - decimals) + abs(value) * 1e-9


def numbers(text: str) -> list[float]:
    return [float(m) for m in NUMBER.findall(normalise(text))]


def unsupported(answer: str, sources: list[str]) -> list[str]:
    known = [n for s in sources for n in numbers(s)]
    bad = []
    for token in NUMBER.findall(normalise(answer)):
        value = float(token)
        if value in (0, 1):
            continue
        tol = _tolerance(token, value)
        if not any(abs(abs(value) - abs(k) * s) <= tol for k in known for s in SCALES):
            bad.append(token)
    return bad


def invented_unit(answer: str) -> bool:
    """wd has no documented unit."""
    return bool(re.search(r"\bwd\b\W{0,6}(?:=|of|is)?\W{0,4}\d+(?:\.\d+)?\s*(?:µm|μm|um\b|nm\b)",
                          answer, re.IGNORECASE))
