"""Turn raw hand landmarks into features that don't depend on where the hand is."""
import numpy as np

MIDDLE_FINGER_BASE = 9  # landmark used as the "hand size" ruler


def normalize(points: np.ndarray, label: str) -> np.ndarray:
    """points: (21, 3) array. label: "Left" or "Right" (the person's real hand).

    Returns a flat vector of 63 numbers:
      1. translated so the wrist is at the origin   -> position in frame doesn't matter
      2. mirrored for left hands                    -> one model works for both hands
      3. divided by wrist-to-middle-knuckle length  -> distance from camera doesn't matter
    """
    pts = np.asarray(points, dtype=np.float32).copy()
    pts -= pts[0]
    if label == "Left":
        pts[:, 0] *= -1
    scale = np.linalg.norm(pts[MIDDLE_FINGER_BASE])
    if scale < 1e-6:
        raise ValueError("Degenerate hand: wrist and middle knuckle coincide.")
    pts /= scale
    return pts.flatten()