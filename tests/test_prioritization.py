from app.utils import clinical_priority


def test_urgent_findings():
    assert clinical_priority("Pneumothorax", 0.40) == "Urgent"
    assert clinical_priority("Pleural Effusion", 0.50) == "Urgent"
    assert clinical_priority("Cardiomegaly", 0.87) == "Urgent"


def test_non_urgent_findings():
    assert clinical_priority("Cardiomegaly", 0.60) == "Moderate"
    assert clinical_priority("Aortic enlargement", 0.30) == "Low"
    assert clinical_priority("No finding", 0.99) == "Low"

