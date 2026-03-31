"""
src/detector.py
---------------
Face detection and emotion classification on static images.
No GUI, no cv2.imshow — all output is written to disk or returned as data.
"""

import cv2
import logging
import numpy as np
from pathlib import Path
from deepface import DeepFace

logger = logging.getLogger(__name__)

EMOTIONS = ["happy", "sad", "angry", "surprise", "fear", "disgust", "neutral"]

# BGR colours for bounding box annotation per emotion
EMOTION_COLORS = {
    "happy":    (0, 210, 255),
    "sad":      (255, 90,  50),
    "angry":    (30,  30, 220),
    "surprise": (0,  200, 200),
    "fear":     (190, 50, 255),
    "disgust":  (50, 180,  60),
    "neutral":  (180, 180, 180),
}

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def load_image(path: Path) -> np.ndarray | None:
    """Load an image from disk. Returns None if unreadable."""
    img = cv2.imread(str(path))
    if img is None:
        logger.warning("Could not read image: %s", path)
    return img


def detect_faces(image: np.ndarray, min_size: int = 40) -> list[tuple]:
    """
    Detect faces using OpenCV Haar Cascade.
    Returns list of (x, y, w, h) tuples.
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detections = cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5,
        minSize=(min_size, min_size)
    )
    if not isinstance(detections, np.ndarray) or len(detections) == 0:
        return []
    return [tuple(d) for d in detections]


def classify_emotion(face_crop: np.ndarray) -> dict | None:
    """
    Run DeepFace FER+ CNN on a face crop.
    Returns normalised emotion score dict or None on failure.
    """
    try:
        result = DeepFace.analyze(
            face_crop,
            actions=["emotion"],
            enforce_detection=False,
            silent=True,
        )
        raw = result[0]["emotion"]
        total = sum(raw.values()) or 1.0
        return {k.lower(): round(v / total * 100, 2)
                for k, v in raw.items() if k.lower() in EMOTIONS}
    except Exception as exc:
        logger.debug("DeepFace error: %s", exc)
        return None


def annotate_image(image: np.ndarray, faces: list[dict]) -> np.ndarray:
    """
    Draw bounding boxes, emotion labels, and score bars onto a copy of the image.
    `faces` is the list of result dicts from process_image().
    No imshow — returns the annotated numpy array.
    """
    out = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    for face in faces:
        x, y, w, h = face["box"]
        emotion = face["dominant_emotion"]
        conf = face["confidence"]
        scores = face["scores"]
        color = EMOTION_COLORS.get(emotion, (200, 200, 200))

        # Bounding box
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)

        # Label bar above box
        label = f"#{face['face_id']}  {emotion.upper()}  {conf:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, font, 0.55, 1)
        bar_y = max(y - th - 10, 0)
        cv2.rectangle(out, (x, bar_y), (x + tw + 8, y), color, -1)
        cv2.putText(out, label, (x + 4, y - 4), font, 0.55,
                    (0, 0, 0), 1, cv2.LINE_AA)

        # Mini score bars inside box
        if scores and w > 80:
            bar_max_w = min(w - 10, 70)
            bar_h = max((min(h, 90)) // len(EMOTIONS) - 2, 4)
            start_y = y + h - min(h, 90) + 4
            for i, emo in enumerate(EMOTIONS):
                score = scores.get(emo, 0.0)
                bw = int(score / 100 * bar_max_w)
                by = start_y + i * (bar_h + 2)
                is_dominant = (emo == emotion)
                fill = color if is_dominant else (80, 80, 80)
                cv2.rectangle(out, (x + 4, by),
                              (x + 4 + bar_max_w, by + bar_h), (40, 40, 40), -1)
                if bw > 0:
                    cv2.rectangle(out, (x + 4, by),
                                  (x + 4 + bw, by + bar_h), fill, -1)

    return out


def process_image(image_path: Path) -> dict:
    """
    Full pipeline for a single image:
      load → detect faces → classify emotions → return structured result dict.

    Returns
    -------
    {
      "file": str,
      "status": "ok" | "no_faces" | "error",
      "face_count": int,
      "faces": [{ face_id, box, dominant_emotion, confidence, scores }],
      "image": np.ndarray   (original image, for annotation)
    }
    """
    result = {
        "file": str(image_path),
        "filename": image_path.name,
        "status": "ok",
        "face_count": 0,
        "faces": [],
        "image": None,
    }

    image = load_image(image_path)
    if image is None:
        result["status"] = "error"
        return result

    result["image"] = image
    boxes = detect_faces(image)

    if not boxes:
        result["status"] = "no_faces"
        logger.info("  No faces detected: %s", image_path.name)
        return result

    for i, box in enumerate(boxes):
        x, y, w, h = box
        crop = image[y:y + h, x:x + w]
        scores = classify_emotion(crop)

        if scores is None:
            scores = {e: 0.0 for e in EMOTIONS}

        dominant = max(scores, key=scores.get)
        confidence = scores[dominant]

        result["faces"].append({
            "face_id": i,
            "box": box,
            "dominant_emotion": dominant,
            "confidence": round(confidence, 2),
            "scores": scores,
        })

    result["face_count"] = len(result["faces"])
    return result


def collect_images(input_path: Path) -> list[Path]:
    """
    Given a path that is either a single image file or a directory,
    return a sorted list of all image file paths to process.
    """
    if input_path.is_file():
        if input_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            return [input_path]
        else:
            logger.error("Unsupported file type: %s", input_path.suffix)
            return []
    elif input_path.is_dir():
        files = sorted([
            p for p in input_path.iterdir()
            if p.suffix.lower() in SUPPORTED_EXTENSIONS
        ])
        logger.info("Found %d image(s) in %s", len(files), input_path)
        return files
    else:
        logger.error("Path does not exist: %s", input_path)
        return []
