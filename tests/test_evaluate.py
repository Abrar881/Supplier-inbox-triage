from evaluate import validate, score, sign_test, compare, render_markdown

G = [{"id": "C1", "disposition": "tasks", "categories": ["stop_sales"]},
     {"id": "C2", "disposition": "duplicate", "categories": []},
     {"id": "C3", "disposition": "human_review", "categories": []},
     {"id": "C4", "disposition": "tasks", "categories": ["contracts", "special_offers"]}]


def P(id, d, c=()):
    return {"id": id, "disposition": d, "categories": list(c)}


def test_validate_flags_every_problem_without_crashing():
    preds = [P("C1", "tasks", ["stop_sales"]), P("C1", "tasks"), P("C9", "maybe"),
             P("C2", "no_action", ["contracts"]), P("C3", "tasks", ["bogus"]),
             {**P("C4", "human_review"), "error": "timeout"}]
    v = validate(preds, {"C1", "C2", "C3", "C4", "C5"})
    assert v["missing"] == ["C5"] and v["extra"] == ["C9"] and v["duplicate_ids"] == ["C1"]
    assert v["invalid_disposition"] == ["C9"] and v["invalid_category"] == ["C3"]
    assert v["categories_on_empty"] == ["C2"] and v["error_records"] == ["C4"]


def test_validate_survives_records_without_id_or_categories():
    preds = ["not a dict", {"disposition": "tasks"}, {"id": "C1", "disposition": "tasks"}]
    v = validate(preds, {"C1"})
    assert v["malformed"] == 2                 # the string and the record with no id
    assert v["invalid_category"] == ["C1"]     # categories key missing
    assert v["count"] == 3


def test_score_counts_actionable_missed_and_missing_preds():
    preds = [P("C1", "no_action"), P("C2", "duplicate"), P("C4", "tasks", ["contracts"])]
    s = score(preds, G, None)
    assert s["n"] == 4 and s["disposition_correct"] == 2
    assert s["actionable_missed"]["count"] == 2 and s["actionable_missed"]["of"] == 3   # C1 + missing C3
    assert s["confusion"]["human_review"]["<missing>"] == 1
    assert s["duplicate"]["precision"] == 1.0 and s["duplicate"]["recall"] == 1.0
    assert s["human_review"]["precision"] is None   # never predicted: 0/0
    assert s["categories"]["both_tasks_n"] == 1 and s["categories"]["exact_match"] == 0
    assert s["categories"]["per_category"]["special_offers"]["fn"] == 1


def test_score_uses_first_prediction_per_id():
    preds = [P("C2", "duplicate"), P("C2", "tasks")]
    assert score(preds, G, {"C2"})["disposition_correct"] == 1


def test_score_respects_id_scope():
    assert score([P("C1", "tasks", ["stop_sales"])], G, {"C1"})["n"] == 1


def test_sign_test_values():
    assert sign_test(0, 0) == 1.0
    assert abs(sign_test(1, 0) - 1.0) < 1e-9
    assert abs(sign_test(5, 0) - 0.0625) < 1e-9


def test_compare_lists_flips():
    a = [P("C1", "tasks", ["stop_sales"]), P("C2", "tasks")]
    b = [P("C1", "no_action"), P("C2", "duplicate")]
    r = compare(a, b, G, {"C1", "C2"})
    assert r["a_right_b_wrong"] == ["C1"] and r["a_wrong_b_right"] == ["C2"]
    assert r["p_value"] == 1.0


def test_render_markdown_shows_counts_and_denominators():
    preds = [P("C1", "tasks", ["stop_sales"]), P("C2", "duplicate")]
    report = {"validation": validate(preds, {"C1", "C2", "C3", "C4"}), "score": score(preds, G, None)}
    md = render_markdown(report)
    assert "2/4 (50.0%)" in md
    assert "n/a" in md        # a 0/0 rate is shown as n/a, not a crash


# ---- review fixes ----
import json as _json
import pytest
from evaluate import main, load_ids


def _write(path, data):
    path.write_text(_json.dumps(data), encoding="utf-8")
    return str(path)


def test_human_review_may_omit_categories():
    v = validate([{"id": "C3", "disposition": "human_review"}], {"C3"})
    assert v["count"] == 0


def test_ids_spec_pointing_at_a_dict_without_key_is_an_error(tmp_path):
    spec = _write(tmp_path / "split.json", {"tune": ["C1"], "eval": ["C2"]})
    with pytest.raises(ValueError):
        load_ids(spec)


def test_cli_without_emails_checks_missing_against_scored_gold(tmp_path, capsys):
    gold = _write(tmp_path / "gold.json", G)
    pred = _write(tmp_path / "pred.json", [P("C99", "tasks"), P("C1", "tasks", ["stop_sales"])])
    ids = _write(tmp_path / "ids.json", ["C1", "C2"])
    main(["--pred", pred, "--gold", gold, "--ids", ids, "--out", str(tmp_path / "out" / "r")])
    report = _json.loads((tmp_path / "out" / "r.json").read_text(encoding="utf-8"))
    assert report["validation"]["missing"] == ["C2"]
    assert report["validation"]["extra_checked"] is False     # needs --emails
    assert "not checked" in capsys.readouterr().out


def test_cli_with_emails_reports_extra_ids(tmp_path, capsys):
    gold = _write(tmp_path / "gold.json", G)
    emails = _write(tmp_path / "emails.json", [{"id": i} for i in ("C1", "C2", "C3", "C4")])
    pred = _write(tmp_path / "pred.json", [P("C99", "tasks")])
    main(["--pred", pred, "--gold", gold, "--emails", emails, "--out", str(tmp_path / "r")])
    report = _json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert report["validation"]["extra"] == ["C99"]
    assert report["validation"]["missing"] == ["C1", "C2", "C3", "C4"]


def test_cli_compare_validates_both_files(tmp_path, capsys):
    gold = _write(tmp_path / "gold.json", G)
    a = _write(tmp_path / "a.json", [P("C1", "tasks", ["stop_sales"]), P("C1", "tasks")])
    b = _write(tmp_path / "b.json", [P("C1", "maybe")])
    main(["--compare", a, b, "--gold", gold, "--ids", _write(tmp_path / "ids.json", ["C1"]),
          "--out", str(tmp_path / "c")])
    report = _json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert report["validation_a"]["duplicate_ids"] == ["C1"]
    assert report["validation_b"]["invalid_disposition"] == ["C1"]
    assert "Validation: A" in capsys.readouterr().out
