import numpy as np

from models.temporal_model import (
    build_temporal_model
)

X = np.load("data/X.npy")
y = np.load("data/y.npy")

model = build_temporal_model(
    sequence_length=X.shape[1],
    feature_dim=X.shape[2]
)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    X,
    y,
    epochs=20,
    batch_size=32,
    validation_split=0.2
)

model.save(
    "models/temporal_model.keras"
)