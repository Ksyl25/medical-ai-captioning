from app.report_generator import generate_report, generate_rule_based_report


def test_rule_based_report_has_safety_language():
    report = generate_rule_based_report(
        [
            {
                "class_name": "Cardiomegaly",
                "confidence": 0.87,
                "confidence_level": "High",
                "clinical_priority": "Urgent",
                "bbox": [1, 2, 3, 4],
            }
        ]
    )
    assert "SUMMARY" in report
    assert "HIGH PRIORITY FINDINGS" in report
    assert "radiologist" in report.lower()
    assert "not a diagnosis" in report.lower()


def test_generate_report_falls_back_without_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    result = generate_report([], "prompt", prefer_medgemma=True)
    assert result.generator == "rule-based"
    assert "fallback" in result.status.lower()
    assert result.report

