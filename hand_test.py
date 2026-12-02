"""Smoke test: open the webcam and draw the 21 hand landmarks.

Setup:
    pip install mediapipe opencv-python
    Download hand_landmarker.task into the same folder as this script
    (see the Hand Landmarker page on developers.google.com/edge/mediapipe).

Press q to quit.
"""
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# We mirror the frame BEFORE detection, and MediaPipe then reports left/right
# swapped (confirmed by testing). This flag corrects the labels back.
FLIP_VIEW = True

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)

cap = cv2.VideoCapture(0)  # 0 = default webcam; try 1 if it opens the wrong camera
if not cap.isOpened():
    raise SystemExit("Could not open the webcam (check permissions / camera index).")

with vision.HandLandmarker.create_from_options(options) as landmarker:
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view so it feels natural
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # OpenCV is BGR, MediaPipe wants RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - start) * 1000)

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        h, w, _ = frame.shape
        # hand_landmarks and handedness are parallel lists: index i = the i-th hand
        for hand, handedness in zip(result.hand_landmarks, result.handedness):
            label = handedness[0].category_name  # "Left" or "Right"
            if FLIP_VIEW:  # frame was mirrored before detection, so swap
                label = "Left" if label == "Right" else "Right"
            color = (0, 255, 0) if label == "Right" else (255, 128, 0)  # BGR
            for lm in hand:  # 21 points, x/y are normalized 0-1
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, color, -1)
            wrist = hand[0]
            cv2.putText(frame, label, (int(wrist.x * w), int(wrist.y * h) + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Hand test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()