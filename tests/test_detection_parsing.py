from app.detectors.chest_xray_detector import parse_yolo_results


class FakeTensor:
    def __init__(self, value):
        self.value = value

    def tolist(self):
        return self.value


class FakeBox:
    cls = FakeTensor([12])
    conf = FakeTensor([0.81])
    xyxy = FakeTensor([[1.2, 2.3, 50.4, 60.5]])


class FakeResult:
    names = {12: "Pneumothorax"}
    boxes = [FakeBox()]


def test_parse_yolo_results():
    detections = parse_yolo_results([FakeResult()])
    assert len(detections) == 1
    detection = detections[0]
    assert detection.class_id == 12
    assert detection.class_name == "Pneumothorax"
    assert detection.confidence_level == "High"
    assert detection.clinical_priority == "Urgent"
    assert detection.bbox == [1.2, 2.3, 50.4, 60.5]

