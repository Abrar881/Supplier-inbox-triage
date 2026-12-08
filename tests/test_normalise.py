from src.normalise import email_text, normalise, tokens


def test_email_text_includes_attachments():
    e = {"body": "Hi", "attachments": [{"filename": "rates.pdf", "text": "Room A 100"}]}
    t = email_text(e)
    assert "Hi" in t and "rates.pdf" in t and "Room A 100" in t


def test_email_text_handles_missing_fields():
    assert email_text({"body": None, "attachments": None}) == ""


def test_normalise_strips_volatile_bits():
    s = "See HTTPS://x.com/a?b=1  and <cid:img001@x> mailto:a@b.com\n\nThanks"
    assert normalise(s) == "see and < thanks"


def test_tokens_lowercases_and_splits():
    assert tokens({"body": "Close  SALES\nnow", "attachments": []}) == ["close", "sales", "now"]
