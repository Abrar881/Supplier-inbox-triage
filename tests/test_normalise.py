from src.normalise import email_text, normalise, tokens, subject_key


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


def test_subject_key_strips_reply_and_forward_prefixes():
    # Re:/Fwd:/RV: (Spanish "reenviado") are added by mail clients, not by the supplier.
    assert subject_key({"subject": "RE: Fwd: rv:  Stop Sales  Hotel X"}) == "stop sales hotel x"
    assert subject_key({"subject": None}) == ""


def test_subject_key_keeps_meaningful_words():
    # "Re-open" is content, not a reply prefix.
    assert subject_key({"subject": "Re-open Hotel X"}) == "re-open hotel x"
