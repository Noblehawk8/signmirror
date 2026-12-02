"""Load the trained model and predict a letter (plus confidence) from a hand."""
import joblib
import numpy as np

from asl_trainer import config
from asl_trainer.features import normalize


class Classifier:
    def __init__(self, model_path=config.MODEL_PATH):
        if not model_path.exists():
            raise FileNotFoundError(
                f"No trained model at {model_path}. Run: python -m asl_trainer.train"
            )
        self._model = joblib.load(model_path)

    @property
    def letters(self) -> list[str]:
        return list(self._model.classes_)

    def predict(self, points: np.ndarray, label: str) -> tuple[str, float]:
        """points: (21, 3) landmarks; label: "Left"/"Right". Returns (letter, confidence 0-1)."""
        features = normalize(points, label).reshape(1, -1)
        probs = self._model.predict_proba(features)[0]
        best = int(np.argmax(probs))
        return str(self._model.classes_[best]), float(probs[best])