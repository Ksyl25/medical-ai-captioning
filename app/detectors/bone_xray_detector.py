"""Placeholder detector for future bone X-ray support.

This repository is structured for multiple medical modalities, but only the
VinBigData chest X-ray detector is implemented. A future bone detector should
follow the same public interface as ChestXrayDetector: load weights, return a
list of app.utils.Detection objects, and keep modality-specific labels here.
"""


class BoneXrayDetector:
    def predict(self, image_path: str):
        raise NotImplementedError("Bone X-ray detection is reserved for a future model.")

