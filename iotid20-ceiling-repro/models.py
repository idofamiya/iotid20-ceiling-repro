"""CNN-GRU of Qaddos et al. (Fig. 7 / Table 2) plus the variants the paper is ambiguous about."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers


def _cnn_branch(x):
    # Text + Algorithm 3: two conv blocks (conv -> batch-norm -> ReLU -> max-pool).
    # Filter counts follow Fig. 7 / Table 2 (128, then 64); kernel size 3.   ASSUMPTION
    for filters in (128, 64):
        x = layers.Conv1D(filters, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling1D(2)(x)
    return layers.Flatten()(x)


def build_cnn_gru(n_features, n_classes, arch="parallel", dropout=0.2, lr=1e-3):
    """arch='parallel': Fig. 7 + text (CNN and GRU branches on the input, concatenated).
    arch='serial':   Algorithm 3 (GRU applied to the CNN feature maps)."""
    inp = layers.Input(shape=(n_features, 1))
    if arch == "parallel":
        c = _cnn_branch(inp)
        g = layers.GRU(128, return_sequences=True)(inp)   # Fig. 7: 52x128
        g = layers.GRU(64, return_sequences=True)(g)      # Fig. 7: 52x64
        g = layers.Flatten()(g)
        h = layers.Concatenate()([c, g])
    elif arch == "serial":
        x = inp
        for filters in (128, 64):
            x = layers.Conv1D(filters, 3, padding="same")(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
            x = layers.MaxPooling1D(2)(x)
        x = layers.GRU(128, return_sequences=True)(x)
        h = layers.GRU(64)(x)
    else:
        raise ValueError(arch)
    h = layers.Dense(64, activation="relu")(h)            # Table 2: hidden neurons 64
    h = layers.Dropout(dropout)(h)
    if n_classes == 2:
        out = layers.Dense(1, activation="sigmoid")(h)
        loss = "binary_crossentropy"
    else:
        out = layers.Dense(n_classes, activation="softmax")(h)
        loss = "sparse_categorical_crossentropy"
    m = models.Model(inp, out, name=f"cnn_gru_{arch}")
    m.compile(optimizer=optimizers.Nadam(learning_rate=lr), loss=loss, metrics=["accuracy"])
    return m


def build_conv1d_cnn(n_features, n_classes, lr=1e-3):
    """The scholar's lightweight Conv1D CNN (their Table II), for the efficiency comparison."""
    inp = layers.Input(shape=(n_features, 1))
    x = layers.Conv1D(32, 3, activation="relu")(inp)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(64, 3, activation="relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    if n_classes == 2:
        out, loss = layers.Dense(1, activation="sigmoid")(x), "binary_crossentropy"
    else:
        out, loss = layers.Dense(n_classes, activation="softmax")(x), "sparse_categorical_crossentropy"
    m = models.Model(inp, out, name="conv1d_cnn")
    m.compile(optimizer=optimizers.Adam(learning_rate=lr), loss=loss, metrics=["accuracy"])
    return m
