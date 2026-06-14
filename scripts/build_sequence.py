import numpy as np

SEQUENCE_LENGTH = 30


def build_sequences(
    features,
    labels
):

    X = []
    y = []

    for i in range(
        len(features)
        - SEQUENCE_LENGTH
        + 1
    ):

        X.append(
            features[
                i:i+SEQUENCE_LENGTH
            ]
        )

        y.append(
            labels[
                i+SEQUENCE_LENGTH-1
            ]
        )

    return (
        np.array(X),
        np.array(y)
    )