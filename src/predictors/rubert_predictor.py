
"""Inference wrapper for the RuBERT support-ticket classifier."""

import json
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# Корневая папка проекта
PROJECT_DIR = Path(__file__).resolve().parents[2]

# Папка с конкретной моделью
MODEL_DIR = PROJECT_DIR / "models" / "rubert"


class RuBERTTicketClassifier:
    def __init__(self, model_dir=MODEL_DIR, device="cpu"):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)

        config_path = self.model_dir / "experiment_config.json"
        labels_path = self.model_dir / "label_mapping.json"

        if not config_path.exists():
            raise FileNotFoundError(
                f"Не найден конфигурационный файл: {config_path}"
            )

        if not labels_path.exists():
            raise FileNotFoundError(
                f"Не найден файл с категориями: {labels_path}"
            )

        with config_path.open(encoding="utf-8") as f:
            self.config = json.load(f)

        with labels_path.open(encoding="utf-8") as f:
            self.labels = json.load(f)

        self.threshold = float(self.config["threshold"])
        self.max_length = int(self.config["max_length"])

        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Не найдена папка модели: {self.model_dir}"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_dir
        )

        self.model.to(self.device)
        self.model.eval()

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Текст обращения не должен быть пустым.")

        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=True,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = self.model(**inputs)
            probabilities = torch.softmax(
                outputs.logits,
                dim=-1
            )[0]

        idx = int(probabilities.argmax().item())
        confidence = float(probabilities[idx].item())

        topic_id = self.labels["id2label"][str(idx)]
        category = self.labels["class_names"].get(
            topic_id,
            topic_id
        )

        needs_human = confidence < self.threshold

        return {
            "topic_id": topic_id,
            "category": category,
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
        _classifier = RuBERTTicketClassifier()

    return _classifier.predict(text)
