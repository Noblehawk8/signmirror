"""Show the model's live prediction on the webcam.

Run from the src/ folder:   python -m asl_trainer.live_demo
Press q to quit.
"""
import cv2

from asl_trainer.classifier import Classifier
from asl_trainer.hand_tracker import HandTracker, draw_hand


def main(camera: int = 0):
    clf = Classifier()
    print("Model knows:", "".join(clf.letters))

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam (check permissions / camera index).")

    with HandTracker(num_hands=1) as tracker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            hands = tracker.detect(frame)

            if hands:
                hand = hands[0]
                letter, conf = clf.predict(hand.points, hand.label)
                draw_hand(frame, hand)
                text = f"{letter}  {conf:.0%}"
                color = (0, 255, 0) if conf >= 0.8 else (0, 165, 255)
            else:
                text, color = "no hand", (255, 255, 255)

            cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
            cv2.imshow("Live demo", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()