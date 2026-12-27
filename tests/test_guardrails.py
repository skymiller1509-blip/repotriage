

def test_low_score_duplicate_downgraded():
    from app.guardrails import validate_triage
    raw = {"duplicates": [{"number": 7, "explanation": "same", "confidence": "high"}], "labels": [], "reply": "Thanks!"}
    out, fixes = validate_triage(raw, {7: 0.09}, {7}, 99, threshold=0.15)
    assert out["duplicates"][0]["confidence"] == "low"
    assert out["is_duplicate"] is False
    assert any("below" in f for f in fixes)
