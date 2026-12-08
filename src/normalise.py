"""Turn an email into clean, comparable text.

Used by the duplicate finder: two copies of the same email should give the
same cleaned text even if links, image codes or spacing differ.
"""
import re

# Bits of text that change between copies of the same email but carry no meaning.
VOLATILE_PATTERNS = [
    r"https?://\S+",   # web links (tracking parameters differ per send)
    r"www\.\S+",       # links without http
    r"cid:\S+",        # embedded-image references
    r"mailto:\S+",     # email links
]


def email_text(email: dict) -> str:
    """Body plus every attachment's filename and text, one string."""
    parts = [email.get("body") or ""]
    for att in email.get("attachments") or []:
        parts.append(att.get("filename") or "")
        parts.append(att.get("text") or "")
    return "\n".join(p for p in parts if p)


def normalise(text: str) -> str:
    """Lowercase, remove volatile bits, squash all whitespace to single spaces."""
    text = text.lower()
    for pattern in VOLATILE_PATTERNS:
        text = re.sub(pattern, " ", text)
    return " ".join(text.split())


def tokens(email: dict) -> list[str]:
    """The cleaned email as a list of words."""
    return normalise(email_text(email)).split()
