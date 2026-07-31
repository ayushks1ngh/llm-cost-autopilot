import logging
import pickle
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from costautopilot.classifier.features import FEATURE_NAMES, feature_vector

logger = logging.getLogger(__name__)

MODEL_PATH = Path("data/classifier.pkl")

_MIN_SAMPLES_PER_CLASS = 2
_MIN_TEST_SAMPLES = 1


class ComplexityClassifier:
    def __init__(self, model_type: str = "random_forest") -> None:
        self.model_type = model_type
        if model_type == "logistic_regression":
            self._model = LogisticRegression(max_iter=1000, class_weight="balanced")
        else:
            self._model = RandomForestClassifier(
                n_estimators=100, max_depth=10, random_state=42, class_weight="balanced"
            )
        self._trained = False
        self._classes: list[int] = []

    def train(self, prompts: list[str], labels: list[int]) -> dict[str, float]:
        X = np.array([feature_vector(p) for p in prompts])
        y = np.array(labels)
        self._classes = sorted(set(y))

        unique_classes, counts = np.unique(y, return_counts=True)
        enough_samples = all(c >= _MIN_SAMPLES_PER_CLASS for c in counts)
        stratify = y if enough_samples and len(unique_classes) > 1 else None

        n_samples = len(X)
        n_classes = len(set(y))

        if n_samples < 4 or (stratify is not None and n_samples < n_classes * 3):
            X_train, y_train = X, y
            X_test, y_test = X, y
        else:
            test_size = max(0.2, _MIN_TEST_SAMPLES / n_samples)
            test_size = min(test_size, 0.5)
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=stratify
                )
            except ValueError:
                X_train, y_train = X, y
                X_test, y_test = X, y

        train_classes = np.unique(y_train)
        if len(train_classes) < 2:
            X_train = X
            y_train = y
            X_test = X
            y_test = y

        self._model.fit(X_train, y_train)

        y_pred = self._model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=self._classes)

        self._trained = True
        logger.info(
            "Classifier trained — accuracy: %.3f on %d samples",
            accuracy,
            n_samples,
        )

        return {
            "accuracy": accuracy,
            "report": report,
            "confusion_matrix": cm.tolist(),
        }

    def predict(self, prompt: str) -> int:
        if not self._trained:
            raise RuntimeError("Classifier not trained. Call train() first.")
        X = np.array([feature_vector(prompt)])
        return int(self._model.predict(X)[0])

    def predict_proba(self, prompt: str) -> list[float]:
        if not self._trained:
            raise RuntimeError("Classifier not trained. Call train() first.")
        X = np.array([feature_vector(prompt)])
        probs = self._model.predict_proba(X)[0]
        if len(probs) < 3:
            full = [0.0] * 3
            for i, cls in enumerate(self._model.classes_):
                full[cls - 1] = probs[i]
            return full
        return probs.tolist()

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "model": self._model,
                    "model_type": self.model_type,
                    "classes": self._classes,
                },
                f,
            )
        logger.info("Classifier saved to %s", path)

    def load(self, path: Path = MODEL_PATH) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._model = data["model"]
        self.model_type = data["model_type"]
        self._classes = data.get("classes", [])
        self._trained = True
        logger.info("Classifier loaded from %s", path)

    @property
    def is_trained(self) -> bool:
        return self._trained

    @property
    def feature_importance(self) -> dict[str, float] | None:
        if hasattr(self._model, "feature_importances_"):
            return dict(zip(FEATURE_NAMES, self._model.feature_importances_, strict=False))
        if hasattr(self._model, "coef_"):
            return dict(
                zip(FEATURE_NAMES, np.abs(self._model.coef_).mean(axis=0).tolist(), strict=False)
            )
        return None
