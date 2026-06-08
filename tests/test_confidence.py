from app.utils import classify_confidence


def test_confidence_levels():
    assert classify_confidence(0.70) == "High"
    assert classify_confidence(0.69) == "Medium"
    assert classify_confidence(0.45) == "Medium"
    assert classify_confidence(0.44) == "Low"

