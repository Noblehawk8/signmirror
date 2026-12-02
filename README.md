# ASL Trainer

## Description

ASL Trainer is a free, open-source study helper for people learning American Sign Language (ASL). It shows you a random sign from a set you choose, watches you through your webcam, and tells you whether you signed it correctly.

It was created because practicing ASL on your own is hard: without a teacher or a signing partner, there's no one to tell you whether your hand shape is right. ASL Trainer gives learners instant feedback, runs entirely on your own computer, and costs nothing to use.

**How it works:**

1. **Hand tracking:** [MediaPipe](https://developers.google.com/mediapipe) Hand Landmarker finds 21 landmark points on your hand in each webcam frame.
2. **Feature extraction:** The landmarks are normalized so the result doesn't depend on where your hand is in the frame or how far it is from the camera.
3. **Classification:** A trained model compares your hand shape to the signs it learned and returns a predicted letter with a confidence score.
4. **Quiz loop:** The app picks a random letter, shows it on screen, and checks your sign. Feedback and your score are drawn on the live video with OpenCV.

> **Status:** Early development. The current goal is a Minimum Viable Product (MVP) that quizzes you on the ASL alphabet (A–Z). See the [Roadmap](#roadmap).

## Features

- Random sign quiz drawn from a set you select
- Live webcam checking using hand landmark tracking
- On-screen target letter, feedback, and running score
- Built-in tools to record your own training samples and train the model
- Runs fully offline, with no account or cloud service needed

## Technologies Used

- **Language:** Python 3.9+
- **Framework:** None (built on the MediaPipe and OpenCV libraries)
- **Database:** None (training samples are stored as CSV files)
- **Tools:** MediaPipe Hand Landmarker (hand tracking), OpenCV (video capture and on-screen overlay)
- **Operating System:** Windows, macOS, and Linux

## Prerequisites

Before installing this project, make sure you have the following:

- Python 3.9 or newer
- `pip` (comes with Python)
- A working webcam
- The MediaPipe `hand_landmarker.task` model file (see [Configuration](#configuration))
- A computer that can run a live webcam feed at a smooth frame rate (a typical laptop from the last several years is fine)

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/<your-username>/asl-trainer.git
   ```

2. Navigate to the project directory:

   ```bash
   cd asl-trainer
   ```

3. (Optional but recommended) Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```

4. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Configuration

**Hand tracking model.** MediaPipe's Hand Landmarker needs a model file called `hand_landmarker.task`. Download it from the [Hand Landmarker page](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker) and place it in the folder you run the scripts from.

**Camera selection.** The app uses your default webcam (index `0`). If the wrong camera opens, change the index in `cv2.VideoCapture(0)` to `1` (or higher).

**Settings.** Constants such as the letter set, confidence thresholds, and file paths will live in `src/asl_trainer/config.py`.

## Usage

First, check that your camera and hand tracking work. This opens the webcam and draws the 21 landmarks on each detected hand (press `q` to quit):

```bash
python hand_test.py
```

To run the trainer:

```bash
python -m asl_trainer.app
```

> The full trainer app is not available yet. Only the hand tracking smoke test above works today.

### Example

A typical practice session will look like this:

1. Launch the app and your webcam feed appears.
2. A target letter, such as **"M"**, is shown on screen.
3. Hold up your hand and make the sign. Keep your whole hand in frame.
4. The app compares your sign to the target and shows whether it was correct.
5. Your score updates and a new random letter appears.

### Training your own model

Anyone can record samples and train the classifier. More hand shapes from more people make the model better for everyone.

```bash
# 1. Record landmark samples for each letter (saved as CSV in data/raw/)
python -m asl_trainer.collect_data

# 2. Train and save the classifier to models/
python -m asl_trainer.train
```

### Tips for best results

- Use good, even lighting and a plain background if you can.
- Keep your whole hand in frame, with your palm or the side of your hand facing the camera as the sign requires.
- The video preview is mirrored so it feels like looking in a mirror.
- Left- and right-handed signers are both welcome.

## Project Structure

```text
asl-trainer/
├── README.md
├── LICENSE                  # MIT
├── requirements.txt
├── data/
│   ├── raw/                 # collected landmark samples (CSV)
│   └── processed/
├── models/                  # trained model file(s)
├── src/asl_trainer/
│   ├── config.py            # constants: letter set, thresholds, paths
│   ├── hand_tracker.py      # MediaPipe wrapper
│   ├── features.py          # landmark normalization
│   ├── collect_data.py      # script to record training samples
│   ├── train.py             # trains and saves the classifier
│   ├── classifier.py        # loads model, predicts a letter and confidence
│   ├── quiz.py              # random sign selection and answer checking
│   ├── ui.py                # OpenCV overlay: target letter, feedback, score
│   └── app.py               # main loop tying it all together
```


> Tests are planned for landmark normalization, quiz logic, and the classifier. They have not been written yet.

## Known Issues

- **Static signs only (for now).** Some letters, such as J and Z, are signed with movement. A single-frame classifier can't fully capture motion, so these need special handling in a later version.
- **Accuracy depends on training data.** The model is only as good as the samples it was trained on, so it may be less reliable for hand shapes, skin tones, or lighting conditions that are underrepresented in the data.
- **It's a study aid, not a teacher.** It can tell you whether your hand shape matches, but it can't replace feedback from fluent signers or Deaf educators.

## Roadmap

- [x] Initial project setup
- [x] Webcam capture and hand landmark detection (smoke test)
- [ ] Landmark normalization
- [ ] Training data collection tool
- [ ] Trained alphabet classifier
- [ ] Random-letter quiz with answer checking
- [ ] On-screen target letter, feedback, and score (MVP)
- [ ] Selectable sign sets and custom practice lists
- [ ] Numbers, then common words and phrases
- [ ] Motion-based signs (J, Z, and beyond)
- [ ] Progress tracking over time
- [ ] Improve documentation
- [ ] Complete testing

## Contributing

Contributions are welcome, whether that's code, bug reports, training data, or feedback from ASL learners and signers!

1. Fork the repository.
2. Create a new feature branch.
3. Make your changes and add or update tests in `tests/`.
4. Commit your changes.
5. Push your branch.
6. Open a pull request describing what you changed and why.

If you're contributing training samples, please only submit recordings of your own hands.

## Security

ASL Trainer is designed to run locally: it doesn't need an internet connection to work, and the training tools save hand landmark coordinates rather than video frames.

If you find a security vulnerability or privacy concern, please report it privately through the repository's GitHub Security Advisories (**Security** tab → **Report a vulnerability**) rather than opening a public issue.

## License

This project is licensed under the MIT License.
See the [LICENSE](LICENSE) file for more information.

## Authors

- **Noblehawk8** 



## Acknowledgments

- [MediaPipe](https://developers.google.com/mediapipe) by Google for hand landmark detection
- [OpenCV](https://opencv.org/) for video capture and drawing
- [ASLense](https://github.com/lestermartinn/ASLense) for inspiration
- The ASL learners, signers, and Deaf community members whose feedback shapes this project