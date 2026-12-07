"""Relative monocular depth via an ONNX model (Depth Anything V2 Small or similar).

The output is not metric. Callers that need it in the visual-odometry scale should
fit an affine map against triangulated points. Larger values mean farther from
the camera after ``predict``; the sign is flipped when a probe says otherwise.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class RelativeDepth:
    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.output_name = self.session.get_outputs()[0].name
        shape = self.input.shape
        self.height = int(shape[2]) if isinstance(shape[2], int) else 518
        self.width = int(shape[3]) if isinstance(shape[3], int) else 518

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_CUBIC)
        image = resized.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image = (image - mean) / std
        blob = np.transpose(image, (2, 0, 1))[None].astype(np.float32)
        output = self.session.run([self.output_name], {self.input.name: blob})[0]
        depth = np.squeeze(output).astype(np.float32)
        if depth.ndim != 2:
            raise RuntimeError(f"unexpected depth output shape {output.shape}")
        depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        # Depth Anything V2's native output is a relative depth (larger = farther).
        # Some ONNX exports emit disparity. Keep the map positive and let the
        # caller inspect the convention against a metric depth image if one exists.
        return depth


def align_depth_affine(relative: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Fit ``reference ≈ scale * relative + shift`` on finite positive pixels."""
    rel = relative.reshape(-1)
    ref = reference.reshape(-1)
    keep = np.isfinite(rel) & np.isfinite(ref) & (ref > 0)
    if int(keep.sum()) < 50:
        return relative
    a = np.column_stack([rel[keep], np.ones(int(keep.sum()))])
    scale, shift = np.linalg.lstsq(a, ref[keep], rcond=None)[0]
    if scale < 0:
        # The network returned disparity. Flip it before the fit.
        rel = -rel
        a = np.column_stack([rel[keep], np.ones(int(keep.sum()))])
        scale, shift = np.linalg.lstsq(a, ref[keep], rcond=None)[0]
        aligned = scale * (-relative) + shift
    else:
        aligned = scale * relative + shift
    return aligned.astype(np.float32)
