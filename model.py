from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dropout, Flatten, Dense
)


def build_model(num_classes: int, input_size: int, dropout_rate: float) -> Sequential:
    """5-layer CNN matching paper architecture (92% accuracy)."""
    model = Sequential([
        # Block 1 — kernel 5×5
        Conv2D(32, (5, 5), activation="relu", input_shape=(input_size, input_size, 1)),
        MaxPooling2D((2, 2)),

        # Block 2
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),

        # Block 3
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),

        # Block 4
        Conv2D(128, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),

        # Block 5
        Conv2D(256, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),

        Dropout(dropout_rate),
        Flatten(),
        Dense(512, activation="relu"),
        Dense(num_classes, activation="softmax"),
    ])
    return model


def compile_model(model, lr: float = 0.001):
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
