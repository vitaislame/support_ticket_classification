"""Inference wrapper for the TF-IDF support-ticket classifier."""

import json
from pathlib import Path
import joblib

# Корневая папка проекта
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Папка с конкретной моделью
MODEL_DIR = PROJECT_DIR / "models" / "tfidf_logreg"


class TicketClassifier:
    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = Path(model_dir)

        with (self.model_dir / "experiment_config.json").open(
            encoding="utf-8"
        ) as f:
            self.config = json.load(f)

        with (self.model_dir / "label_mapping.json").open(
            encoding="utf-8"
        ) as f:
            self.labels = json.load(f)

        model_path = self.model_dir / self.config["model_file"]

        if not model_path.exists():
            raise FileNotFoundError(
                f"Не найдена модель: {model_path}. "
                "Экспортируйте её из 02_modeling.ipynb."
            )

        self.model = joblib.load(model_path)
        self.threshold = float(self.config["threshold"])

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Текст обращения не должен быть пустым.")

        probabilities = self.model.predict_proba([text])[0]

        classes = self.model.named_steps["classifier"].classes_

        idx = int(probabilities.argmax())
        topic_id = str(classes[idx])
        confidence = float(probabilities[idx])

        needs_human = confidence < self.threshold

        return {
            "topic_id": topic_id,
            "category": self.labels.get(topic_id, topic_id),
            "confidence": confidence,
            "decision": (
                "manual_review" if needs_human else "automatic"
            ),
            "needs_human": needs_human,
            "threshold": self.threshold
        }


_classifier = None


def classify_ticket(text):
    global _classifier

    if _classifier is None:
        _classifier = TicketClassifier()

    return _classifier.predict(text)
