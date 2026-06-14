from tensorflow.keras import layers
from tensorflow.keras import models


def build_yawn_encoder():

    inputs = layers.Input(
        shape=(96, 96, 3)
    )

    x = layers.Rescaling(1.0 / 255)(inputs)

    x = layers.Conv2D(
        32,
        3,
        activation="relu"
    )(x)

    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(
        64,
        3,
        activation="relu"
    )(x)

    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(
        128,
        3,
        activation="relu"
    )(x)

    x = layers.MaxPooling2D()(x)

    x = layers.Flatten()(x)

    features = layers.Dense(
        256,
        activation="relu",
        name="feature_vector"
    )(x)

    outputs = layers.Dense(
        1,
        activation="sigmoid"
    )(features)

    model = models.Model(
        inputs,
        outputs,
        name="yawn_encoder"
    )

    return model