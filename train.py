import os
import yaml
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, TensorBoard

from src.model import build_model, compile_model
from src.augmentation import get_generators


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def train(config_path="configs/config.yaml"):
    cfg = load_config(config_path)
    os.makedirs("models", exist_ok=True)
    os.makedirs(cfg["paths"]["logs"], exist_ok=True)

    train_data, val_data = get_generators(cfg, cfg["paths"]["processed_data"])

    model = build_model(
        num_classes=cfg["model"]["num_classes"],
        input_size=cfg["model"]["input_size"],
        dropout_rate=cfg["model"]["dropout_rate"],
    )
    model = compile_model(model, lr=cfg["training"]["learning_rate"])
    model.summary()

    callbacks = [
        ModelCheckpoint(
            cfg["paths"]["model_save"],
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
        TensorBoard(log_dir=cfg["paths"]["logs"]),
    ]

    history = model.fit(
        train_data,
        epochs=cfg["training"]["epochs"],
        validation_data=val_data,
        callbacks=callbacks,
    )
    return history


if __name__ == "__main__":
    train()
