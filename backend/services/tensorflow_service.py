from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf


@dataclass
class TensorFlowDetectionResult:
    regions: list[tuple[int, int, int, int]]
    engine: str
    model_loaded: bool


class TensorFlowService:
    def __init__(self) -> None:
        self.model_path = Path(__file__).resolve().parents[2] / "models" / "face_detector"
        self.model = self._load_model()

    def detect_faces(self, image: np.ndarray) -> TensorFlowDetectionResult:
        tensor = self._prepare_tensor(image)

        if self.model is None:
            return TensorFlowDetectionResult(
                regions=[],
                engine="tensorflow-preprocessing",
                model_loaded=False,
            )

        predictions = self._predict(tensor)
        regions = self._parse_predictions(predictions, image.shape)
        return TensorFlowDetectionResult(
            regions=regions,
            engine="tensorflow-model",
            model_loaded=True,
        )

    def _load_model(self) -> Any | None:
        if not self.model_path.exists():
            return None

        try:
            return tf.keras.models.load_model(self.model_path)
        except Exception:
            return tf.saved_model.load(str(self.model_path))

    def _prepare_tensor(self, image: np.ndarray) -> tf.Tensor:
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized_image = cv2.resize(rgb_image, (224, 224))
        tensor = tf.convert_to_tensor(resized_image, dtype=tf.float32)
        tensor = tf.expand_dims(tensor / 255.0, axis=0)
        return tensor

    def _predict(self, tensor: tf.Tensor):
        if hasattr(self.model, "signatures") and "serving_default" in self.model.signatures:
            predictions = self.model.signatures["serving_default"](tensor)
            return next(iter(predictions.values()))

        return self.model(tensor, training=False)

    def _parse_predictions(self, predictions, image_shape: tuple[int, int, int]) -> list[tuple[int, int, int, int]]:
        prediction_array = np.asarray(predictions)
        if prediction_array.size == 0:
            return []

        height, width = image_shape[:2]
        prediction_array = np.reshape(prediction_array, (-1, prediction_array.shape[-1]))
        regions: list[tuple[int, int, int, int]] = []

        for row in prediction_array:
            if len(row) < 5:
                continue

            score = float(row[4])
            if score < 0.5:
                continue

            x1 = int(float(row[0]) * width)
            y1 = int(float(row[1]) * height)
            x2 = int(float(row[2]) * width)
            y2 = int(float(row[3]) * height)

            x1 = max(0, min(width - 1, x1))
            y1 = max(0, min(height - 1, y1))
            x2 = max(x1 + 1, min(width, x2))
            y2 = max(y1 + 1, min(height, y2))

            regions.append((x1, y1, x2 - x1, y2 - y1))

        return regions
