"""Record labeled landmark samples for one letter.

Run from the src/ folder:
    python -m asl_trainer.collect_data A
    python -m asl_trainer.collect_data B --session me

Controls:  SPACE = start/stop recording     q = quit

Use the SAME --session name for all letters in one sitting, and a new name when
you record on a different day / with a different person / different lighting.
"""
import argparse
import csv

import cv2

from asl_trainer import config
from asl_trainer.features import normalize
from asl_trainer.hand_tracker import HandTracker, draw_hand


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("letter", help="the letter you will be signing")
    parser.add_argument("--session", default="s1", help="recording session name (default: s1)")
    parser.add_argument("--count", type=int, default=300, help="samples to collect (default: 300)")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    args = parser.parse_args()

    letter = args.letter.upper()
    if letter not in config.LETTERS:
        raise SystemExit(f"'{letter}' is not in the letter set: {''.join(config.LETTERS)}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit("Could not open the webcam (check permissions / camera index).")

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    is_new = not config.SAMPLES_CSV.exists()
    recording, saved, frame_i = False, 0, 0

    with HandTracker(num_hands=1) as tracker, open(config.SAMPLES_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(config.CSV_HEADER)

        while saved < args.count:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            hands = tracker.detect(frame)
            hand = hands[0] if hands else None
            if hand:
                draw_hand(frame, hand)

            frame_i += 1
            if recording and hand and frame_i % config.SAVE_EVERY_N_FRAMES == 0:
                writer.writerow([letter, args.session, *normalize(hand.points, hand.label)])
                saved += 1

            status = "RECORDING" if recording else "paused (SPACE to start)"
            if not hand:
                status += "  - no hand seen"
            cv2.putText(frame, f"Letter {letter}: {saved}/{args.count}  {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if recording else (255, 255, 255), 2)
            cv2.imshow("Collect data", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                recording = not recording

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} samples for '{letter}' to {config.SAMPLES_CSV}")


if __name__ == "__main__":
    main()