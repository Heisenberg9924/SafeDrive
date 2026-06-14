import tensorflow as tf


def build_temporal_model(
    sequence_length=30,
    feature_dim=5
):

    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(
                sequence_length,
                feature_dim
            )
        ),

        tf.keras.layers.LSTM(
            64,
            return_sequences=False
        ),

        tf.keras.layers.Dropout(0.3),

        tf.keras.layers.Dense(
            32,
            activation="relu"
        ),

        tf.keras.layers.Dense(
            2,
            activation="softmax"
        )

    ])

    return model