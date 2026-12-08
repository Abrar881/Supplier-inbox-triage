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


# Prefixes mail clients add when replying/forwarding (English + Spanish "RV" = reenviado,
# French "TR", German "AW"/"WG"). The colon is required, so "Re-open" is left alone.
REPLY_PREFIX = re.compile(r"^\s*(re|fwd?|rv|tr|aw|wg)\s*:\s*", re.IGNORECASE)


def subject_key(email: dict) -> str:
    """Subject without reply/forward prefixes, cleaned like the body.

    Used in the exact-duplicate key: identical bodies with different subjects
    (e.g. STOP SALES vs RE-OPEN) must not be auto-marked duplicate.
    """
    subject = email.get("subject") or ""
    while REPLY_PREFIX.match(subject):              # strip "RE: Fwd: rv:" one at a time
        subject = REPLY_PREFIX.sub("", subject, count=1)
    return normalise(subject)
