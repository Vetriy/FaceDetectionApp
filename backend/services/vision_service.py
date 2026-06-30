import base64
from pathlib import Path

import cv2
import numpy as np

from services.tensorflow_service import TensorFlowService


class VisionService:
    def __init__(self) -> None:
        base_dir = Path(__file__).resolve().parents[1]
        self.face_cascade = cv2.CascadeClassifier(
            str(base_dir / "cascades" / "haarcascade_frontalface_default.xml")
        )
        self.eye_cascade = cv2.CascadeClassifier(
            str(base_dir / "cascades" / "haarcascade_eye.xml")
        )
        self.tensorflow_service = TensorFlowService()

        if self.face_cascade.empty():
            raise RuntimeError("Face cascade file was not loaded")
        if self.eye_cascade.empty():
            raise RuntimeError("Eye cascade file was not loaded")

    def detect(self, image_bytes: bytes) -> dict:
        image = self._decode_image(image_bytes)
        processed_image = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        tensorflow_result = self.tensorflow_service.detect_faces(image)
        faces = tensorflow_result.regions

        if not faces:
            faces = self._detect_faces_with_haar(gray)

        result_faces = []
        total_eyes = 0

        for face in faces:
            x, y, width, height = face
            cv2.rectangle(processed_image, (x, y), (x + width, y + height), (0, 255, 0), 2)

            eye_region = gray[y + height // 4 : y + height // 4 + height // 3, x : x + width]
            eyes = self.eye_cascade.detectMultiScale(eye_region, scaleFactor=1.1, minNeighbors=3, minSize=(15, 15))

            result_eyes = []
            for eye_x, eye_y, eye_width, eye_height in eyes:
                absolute_eye = {
                    "x": int(x + eye_x),
                    "y": int(y + height // 4 + eye_y),
                    "width": int(eye_width),
                    "height": int(eye_height),
                }
                cv2.rectangle(
                    processed_image,
                    (absolute_eye["x"], absolute_eye["y"]),
                    (absolute_eye["x"] + absolute_eye["width"], absolute_eye["y"] + absolute_eye["height"]),
                    (255, 0, 0),
                    2,
                )
                result_eyes.append(absolute_eye)

            total_eyes += len(result_eyes)
            result_faces.append(
                {
                    "x": int(x),
                    "y": int(y),
                    "width": int(width),
                    "height": int(height),
                    "eyes": result_eyes,
                }
            )

        return {
            "face_count": len(result_faces),
            "eye_count": total_eyes,
            "faces": result_faces,
            "engine": tensorflow_result.engine if tensorflow_result.regions else "opencv-haar-fallback",
            "tensorflow": {
                "model_loaded": tensorflow_result.model_loaded,
                "preprocessing_used": True,
            },
            "image": self._encode_image(processed_image),
        }

    def _detect_faces_with_haar(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return [(int(x), int(y), int(width), int(height)) for x, y, width, height in faces]

    def _decode_image(self, image_bytes: bytes) -> np.ndarray:
        array = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode image")
        return image

    def _encode_image(self, image: np.ndarray) -> str:
        success, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not success:
            raise ValueError("Could not encode result image")
        return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")
