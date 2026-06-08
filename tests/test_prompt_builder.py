from app.prompt_builder import build_medical_prompt


def test_prompt_contains_required_sections_and_fields():
    prompt = build_medical_prompt(
        [
            {
                "class_id": 3,
                "class_name": "Cardiomegaly",
                "confidence": 0.87,
                "confidence_level": "High",
                "bbox": [10, 20, 100, 150],
                "clinical_priority": "Urgent",
            }
        ]
    )
    for section in ["SUMMARY", "HIGH PRIORITY FINDINGS", "UNCERTAIN FINDINGS", "RECOMMENDATIONS", "DISCLAIMER"]:
        assert section in prompt
    assert "Cardiomegaly" in prompt
    assert "87.0%" in prompt
    assert "Urgent" in prompt
    assert "Do not claim diagnostic certainty" in prompt

