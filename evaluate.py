import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import yaml


def evaluate(model_path="models/best_model.h5", config_path="configs/config.yaml"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    size = cfg["model"]["input_size"]
    batch = cfg["training"]["batch_size"]
    classes = cfg["classes"]

    model = load_model(model_path)

    test_gen = ImageDataGenerator(rescale=1.0 / 255)
    test_data = test_gen.flow_from_directory(
        cfg["paths"]["processed_data"],
        target_size=(size, size),
        batch_size=batch,
        color_mode="grayscale",
        class_mode="categorical",
        shuffle=False,
    )

    preds = model.predict(test_data)
    y_pred = np.argmax(preds, axis=1)
    y_true = test_data.classes

    print(classification_report(y_true, y_pred, target_names=classes))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=classes, yticklabels=classes, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("docs/confusion_matrix.png")
    plt.show()


if __name__ == "__main__":
    evaluate()
