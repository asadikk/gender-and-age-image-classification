"""Predict gender and age.

python -m gender_age.predict photo.jpg            # writes photo_predicted.jpg
python -m gender_age.predict --webcam             # live, press q to quit
python -m gender_age.predict --test-set           # writes results/test_predictions.csv
"""
import argparse
import hashlib
import ssl
import urllib.request
from pathlib import Path

import certifi
import cv2
import keras
import numpy as np
import pandas as pd

from . import config, data

YUNET_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
# In the training crops the face box is about 58% of the image height.
CROP_SCALE = 1 / 0.58
MAX_DETECT_SIDE = 1280


def load_detector():
    path = config.MODEL_DIR / "face_detection_yunet_2023mar.onnx"
    if not path.exists():
        print("Downloading the YuNet face detector (230 KB)...")
        # Python from python.org has no root certificates by default.
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(YUNET_URL, timeout=30, context=context) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != YUNET_SHA256:
            raise RuntimeError("Face detector download failed its checksum")
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    return cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.7)


def detect_faces(detector, image):
    """Return (x, y, width, height) boxes in pixels of `image`."""
    h, w = image.shape[:2]
    scale = min(1.0, MAX_DETECT_SIDE / max(h, w))
    small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
    detector.setInputSize((small.shape[1], small.shape[0]))
    faces = detector.detect(small)[1]
    return [] if faces is None else [tuple(f[:4] / scale) for f in faces]


def crop_face(image, box):
    """Square crop with the same framing as the training images, edges repeated."""
    x, y, w, h = box
    side = max(2, round(max(w, h) * CROP_SCALE))
    left, top = round(x + w / 2 - side / 2), round(y + h / 2 - side / 2)
    ih, iw = image.shape[:2]
    rows = np.clip(np.arange(top, top + side), 0, ih - 1)
    cols = np.clip(np.arange(left, left + side), 0, iw - 1)
    return image[rows][:, cols]


def predict_faces(model, detector, image):
    boxes = detect_faces(detector, image)
    if not boxes:
        return []
    size = model.input_shape[1]
    crops = []
    for box in boxes:
        crop = cv2.cvtColor(crop_face(image, box), cv2.COLOR_BGR2RGB)
        method = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_LINEAR
        crops.append(cv2.resize(crop, (size, size), interpolation=method))
    out = model.predict_on_batch(np.stack(crops).astype("float32"))
    results = []
    for box, p_male, age in zip(boxes, np.ravel(out["gender_output"]), np.ravel(out["age_output"])):
        male = p_male >= 0.5
        results.append({
            "box": [round(float(v)) for v in box],
            "gender": config.GENDER_NAMES[int(male)],
            "gender_confidence": float(p_male if male else 1 - p_male),
            "age": max(0.0, float(age)),
        })
    return results


def draw(image, results):
    image = image.copy()
    unit = max(image.shape[:2]) / 1000
    for r in results:
        x, y, w, h = r["box"]
        label = f"{r['gender']} {r['gender_confidence']:.0%}, {r['age']:.0f}"
        thickness = max(1, round(2 * unit))
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 200, 0), thickness)
        cv2.putText(image, label, (max(0, x), max(round(24 * unit), y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.4, 0.8 * unit), (0, 200, 0), thickness,
                    cv2.LINE_AA)
    return image


def run_images(model, paths):
    detector = load_detector()
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path}: could not read this image")
            continue
        results = predict_faces(model, detector, image)
        if not results:
            print(f"{path}: no face found")
            continue
        for r in results:
            print(f"{path}: {r['gender']} ({r['gender_confidence']:.0%}), age {r['age']:.0f}")
        out = path.with_name(f"{path.stem}_predicted.jpg")
        cv2.imwrite(str(out), draw(image, results))
        print("Saved", out)


def run_webcam(model):
    detector = load_detector()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Could not open the webcam. Check the terminal's camera permission.")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            cv2.imshow("Gender and age (q to quit)", draw(frame, predict_faces(model, detector, frame)))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def run_test_set(model):
    df = pd.read_csv(config.TEST_CSV)
    out = model.predict(data.make_dataset(df, model.input_shape[1]), verbose=0)
    df["gender"] = (out["gender_output"].ravel() >= 0.5).astype(int)
    df["age"] = out["age_output"].ravel().clip(0).round().astype(int)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    path = config.RESULTS_DIR / "test_predictions.csv"
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} predictions to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*", type=Path)
    p.add_argument("--webcam", action="store_true")
    p.add_argument("--test-set", action="store_true")
    p.add_argument("--model", default="mobilenet", help="name used when training")
    args = p.parse_args()
    if not (args.images or args.webcam or args.test_set):
        p.error("give an image path, --webcam or --test-set")
    model = keras.models.load_model(config.model_path(args.model))
    if args.images:
        run_images(model, args.images)
    if args.test_set:
        run_test_set(model)
    if args.webcam:
        run_webcam(model)


if __name__ == "__main__":
    main()
