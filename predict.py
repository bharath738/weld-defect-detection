import numpy as np
import cv2
import yaml
from tensorflow.keras.models import load_model


def preprocess(img_path: str, size: int) -> np.ndarray:
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (size, size))
    img = img / 255.0
    return img.reshape(1, size, size, 1)


def predict(img_path: str, model_path="models/best_model.h5", config_path="configs/config.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    model = load_model(model_path)
    img = preprocess(img_path, cfg["model"]["input_size"])
    probs = model.predict(img)[0]
    idx = np.argmax(probs)
    label = cfg["classes"][idx]
    print(f"Predicted: {label} ({probs[idx]*100:.2f}%)")
    return label, probs


if __name__ == "__main__":
    import sys
    predict(sys.argv[1])
