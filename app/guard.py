"""Basic checks that run before the LLM is called. Pattern matching only, not a full guardrail."""
import re

INJECTION = [
    r"\b(ignore|disregard|forget|override)\b.{0,40}\b(instructions?|rules?|prompt)\b",
    r"\b(system|hidden|developer)\s+prompt\b",
    r"\byou are now\b|\bpretend to be\b|\bjailbreak\b",
    r"\b(api[ _-]?key|password|secret|\.env)\b",
]
TOPIC = (r"gain|ugb|bandwidth|phase|margin|noise|power|vdd|supply|volt|temp|degree|hot|cold|corner|"
         r"\b(wd|ss|tt|ff|sf|fs|nf|pm|gm)\b|op.?amp|amplifier|cmrr|psrr|slew|settling|rise|fall|"
         r"rout|resistance|current|output|parameter|plot|sweep|datasheet|stab|simulat|model|accura")


def check(message: str) -> str | None:
    """Returns a refusal message, or None if the question may go to the LLM."""
    text = message.lower()
    if any(re.search(p, text) for p in INJECTION):
        return "Blocked: this looks like an attempt to change my instructions or read secrets."
    if not re.search(TOPIC, text):
        return ("I can only answer questions about this op-amp. "
                "Try naming a parameter, such as gain, UGB or phase margin.")
    return None
