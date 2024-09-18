from tensorflow.keras.preprocessing.image import ImageDataGenerator


def get_train_datagen(cfg):
    aug = cfg["augmentation"]
    return ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=aug["rotation_range"],
        shear_range=aug["shear_range"],
        zoom_range=aug["zoom_range"],
        brightness_range=aug["brightness_range"],
        horizontal_flip=aug["horizontal_flip"],
        fill_mode="nearest",
        validation_split=1 - cfg["training"]["train_split"],
    )


def get_val_datagen():
    return ImageDataGenerator(rescale=1.0 / 255)


def get_generators(cfg, data_dir):
    size = cfg["model"]["input_size"]
    batch = cfg["training"]["batch_size"]
    train_gen = get_train_datagen(cfg)
    val_gen = get_val_datagen()

    train_data = train_gen.flow_from_directory(
        data_dir,
        target_size=(size, size),
        batch_size=batch,
        color_mode="grayscale",
        class_mode="categorical",
        subset="training",
        seed=cfg["training"]["seed"],
    )
    val_data = val_gen.flow_from_directory(
        data_dir,
        target_size=(size, size),
        batch_size=batch,
        color_mode="grayscale",
        class_mode="categorical",
        subset="validation",
        seed=cfg["training"]["seed"],
    )
    return train_data, val_data
