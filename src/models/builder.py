"""Model layer: arsitektur VGG16 transfer learning."""
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16

import config


def build_model() -> keras.Model:
    base = VGG16(include_top=False, weights="imagenet",
                 input_shape=config.INPUT_SHAPE, name="vgg16")
    base.trainable = False                       # fase 1: dibekukan

    inputs = keras.Input(shape=config.INPUT_SHAPE)
    # Augmentasi hanya aktif saat training
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.15)(x)
    x = layers.RandomTranslation(0.1, 0.1)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(config.NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="fer_vgg16")


def compile_model(model: keras.Model, lr: float) -> None:
    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=keras.losses.CategoricalCrossentropy(
            label_smoothing=config.LABEL_SMOOTHING),
        metrics=["accuracy"],
    )


def unfreeze_last_block(model: keras.Model,
                        from_block: str = config.UNFREEZE_FROM) -> None:
    """Fase 2: buka layer VGG16 mulai dari `from_block` sampai block5."""
    base = model.get_layer("vgg16")
    base.trainable = True
    start = int(from_block.replace("block", ""))
    for layer in base.layers:
        name = layer.name
        layer.trainable = name.startswith("block") and int(name[5]) >= start
