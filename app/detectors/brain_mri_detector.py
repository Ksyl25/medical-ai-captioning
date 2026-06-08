"""Placeholder detector for future brain MRI support.

Brain MRI detection will likely require modality-specific preprocessing,
orientation handling, and label definitions. The class is present so the
application architecture can grow without reshaping the current chest X-ray API.
"""


class BrainMriDetector:
    def predict(self, image_path: str):
        raise NotImplementedError("Brain MRI detection is reserved for a future model.")

