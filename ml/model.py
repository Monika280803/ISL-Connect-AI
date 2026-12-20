"""Model definitions (Keras). All take input (sequence_length, 225) and output softmax over classes."""
from __future__ import annotations

import keras
from keras import layers


def build_lstm(seq_len: int, n_features: int, n_classes: int, dropout: float = 0.4,
               lr: float = 1e-3) -> keras.Model:
    """Baseline from the project brief: LSTM(64, seq) -> Dropout -> LSTM(128) -> Dense(64) -> Dropout -> softmax."""
    model = keras.Sequential([
        keras.Input(shape=(seq_len, n_features), name="landmark_sequence"),
        layers.LSTM(64, return_sequences=True, name="lstm_1"),
        layers.Dropout(dropout, name="dropout_1"),
        layers.LSTM(128, name="lstm_2"),
        layers.Dense(64, activation="relu", name="dense_1"),
        layers.Dropout(dropout, name="dropout_2"),
        layers.Dense(n_classes, activation="softmax", name="gesture_probabilities"),
    ], name="isl_lstm")
    _compile(model, lr)
    return model


def build_small_lstm(seq_len, n_features, n_classes, dropout=0.4, lr=1e-3):
    model = keras.Sequential([
        keras.Input(shape=(seq_len, n_features), name="landmark_sequence"),
        layers.LSTM(48, name="lstm_1"),
        layers.Dropout(dropout),
        layers.Dense(32, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(n_classes, activation="softmax", name="gesture_probabilities"),
    ], name="isl_small_lstm")
    _compile(model, lr)
    return model


def build_gru(seq_len, n_features, n_classes, dropout=0.4, lr=1e-3):
    model = keras.Sequential([
        keras.Input(shape=(seq_len, n_features), name="landmark_sequence"),
        layers.GRU(64, return_sequences=True),
        layers.Dropout(dropout),
        layers.GRU(96),
        layers.Dense(64, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(n_classes, activation="softmax", name="gesture_probabilities"),
    ], name="isl_gru")
    _compile(model, lr)
    return model


ARCHITECTURES = {"lstm": build_lstm, "small_lstm": build_small_lstm, "gru": build_gru}


def _compile(model, lr):
    # integer class labels -> sparse categorical cross-entropy
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
