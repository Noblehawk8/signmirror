"""Thin wrapper around MediaPipe's HandLandmarker."""
import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from asl_trainer import config


@dataclass
class Hand:
    points: np.ndarray  # (21, 3): x, y in pixels; z on the same scale as x
    label: str          # "Left" or "Right" = the person's real hand


class HandTracker:
    def __init__(self, num_hands: int = 1, mirrored: bool = True):
        """mirrored=True means frames are flipped BEFORE detection (as in
        hand_test.py), which makes MediaPipe's Left/Right labels come out swapped.
        We swap them back so `label` is the person's real hand."""
        if not config.HAND_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Missing {config.HAND_MODEL_PATH}. Download hand_landmarker.task "
                "(see the Hand Landmarker page on developers.google.com/edge/mediapipe) "
                "and put it in the models/ folder."
            )
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(config.HAND_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mirrored = mirrored
        self._start = time.time()
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray) -> list[Hand]:
        h, w, _ = frame_bgr.shape
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((time.time() - self._start) * 1000), self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(mp_image, ts)

        hands = []
        for lms, handedness in zip(result.hand_landmarks, result.handedness):
            label = handedness[0].category_name
            if self._mirrored:
                label = "Left" if label == "Right" else "Right"
            # Convert 0-1 coords to pixels so x and y have the same scale.
            pts = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in lms], dtype=np.float32)
            hands.append(Hand(pts, label))
        return hands

    def close(self):
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def draw_hand(frame, hand: Hand, color=(0, 255, 0)):
    for x, y, _ in hand.points:
        cv2.circle(frame, (int(x), int(y)), 4, color, -1)