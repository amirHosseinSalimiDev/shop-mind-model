"""Train the ranking model and save its model, contract, and metrics."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

from .config import (
    PROJECT_DIR,
    MODEL_INPUT_COUNT,
    MODEL_SEED,
    NEGATIVE_RATIO,
    DATA_DIR,
    OUTPUT_DIR,
    PRODUCT_FEATURE_COUNT,
    SPLIT_SEED,
    project_path,
)
from .data import build_purchase_history, clean_tables, load_tables
from .features import encode_products
from .ranking import build_training_pairs, evaluate_ranker, split_users


def build_model() -> keras.Model:
    """Build a small model with explicit user-product feature interactions."""
    inputs = keras.Input(shape=(MODEL_INPUT_COUNT,), name="user_and_product")
    values = layers.Reshape((MODEL_INPUT_COUNT, 1))(inputs)
    user = layers.Flatten()(layers.Cropping1D((0, PRODUCT_FEATURE_COUNT))(values))
    product = layers.Flatten()(layers.Cropping1D((PRODUCT_FEATURE_COUNT, 0))(values))
    interaction = layers.Multiply()([user, product])
    values = layers.Concatenate()([user, product, interaction])

    for width in (32, 16):
        values = layers.Dense(
            width,
            activation="relu",
            kernel_regularizer=regularizers.l2(1e-4),
        )(values)
        values = layers.Dropout(0.25)(values)

    scores = layers.Dense(1, activation="sigmoid", name="relevance_score")(values)
    model = keras.Model(inputs, scores, name="shopmind_interaction_ranker")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    return model


def train_model(model, train_inputs, train_labels, validation_inputs, validation_labels):
    """Train until validation loss stops improving and restore the best weights."""
    stop_early = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        min_delta=0.0005,
        restore_best_weights=True,
    )
    history = model.fit(
        train_inputs,
        train_labels,
        validation_data=(validation_inputs, validation_labels),
        epochs=80,
        batch_size=32,
        shuffle=True,
        callbacks=[stop_early],
        verbose=0,
    )
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    return {
        "epochs_run": len(history.history["loss"]),
        "best_epoch": best_epoch,
        "best_validation_loss": float(history.history["val_loss"][best_epoch - 1]),
        "best_validation_auc": float(history.history["val_auc"][best_epoch - 1]),
    }


def _save_outputs(model, feature_data, report):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model_path = OUTPUT_DIR / "recommendation_model.keras"
    model.save(model_path)

    metadata = {
        "feature_dimension": len(feature_data.names),
        "feature_names": feature_data.names,
        "model_input_dimension": MODEL_INPUT_COUNT,
        "model_input_contract": "concatenate(user_profile, candidate_product_features)",
        "model_output": "sigmoid candidate relevance score; not a purchase probability",
        "numeric_preprocessing": feature_data.numeric_preprocessing,
    }
    (OUTPUT_DIR / "feature_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUTPUT_DIR / "recommendation_evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved model: {project_path(model_path)}")
    print(f"Saved metadata: {project_path(OUTPUT_DIR / 'feature_metadata.json')}")


def main():
    """Run every training step in order."""
    np.random.seed(SPLIT_SEED)
    tf.keras.utils.set_random_seed(MODEL_SEED)
    tf.config.experimental.enable_op_determinism()

    tables = clean_tables(load_tables())
    feature_data = encode_products(tables)
    purchases = build_purchase_history(tables)
    train_users, validation_users, test_users = split_users(
        feature_data.products, purchases
    )
    previous_model_path = PROJECT_DIR / "artifacts" / "recommendation_model.keras"
    previous_metrics = None
    if previous_model_path.is_file():
        previous_model = keras.models.load_model(previous_model_path)
        previous_metrics = evaluate_ranker(
            test_users,
            train_users,
            feature_data.products,
            feature_data.vectors,
            purchases,
            previous_model,
        )
    train_inputs, train_labels, train_counts = build_training_pairs(
        train_users,
        feature_data.products,
        feature_data.vectors,
        purchases,
        negative_ratio=NEGATIVE_RATIO,
        seed=SPLIT_SEED,
    )
    validation_inputs, validation_labels, validation_counts = build_training_pairs(
        validation_users,
        feature_data.products,
        feature_data.vectors,
        purchases,
        negative_ratio=NEGATIVE_RATIO,
        seed=SPLIT_SEED + 1,
    )

    model = build_model()
    training_summary = train_model(
        model, train_inputs, train_labels, validation_inputs, validation_labels
    )

    validation_metrics = evaluate_ranker(
        validation_users,
        train_users,
        feature_data.products,
        feature_data.vectors,
        purchases,
        model,
    )
    test_metrics = evaluate_ranker(
        test_users,
        train_users,
        feature_data.products,
        feature_data.vectors,
        purchases,
        model,
    )

    report = {
        "dataset_dir": project_path(DATA_DIR),
        "seed": SPLIT_SEED,
        "model_seed": MODEL_SEED,
        "products": int(len(feature_data.products)),
        "users": int(len(tables.users)),
        "completed_orders": int(len(tables.orders)),
        "valid_completed_interactions": int(len(purchases)),
        "feature_dimension": len(feature_data.names),
        "model_input_dimension": MODEL_INPUT_COUNT,
        "user_split_sizes": {
            "train": len(train_users),
            "validation": len(validation_users),
            "test": len(test_users),
        },
        "training_pairs": train_counts,
        "validation_pairs": validation_counts,
        "model": {
            "architecture": "feature_interaction_mlp",
            "hidden_units": [32, 16],
            "dropout": 0.25,
            "negative_ratio": NEGATIVE_RATIO,
            "parameters": int(model.count_params()),
        },
        "training": training_summary,
        "validation_ranking": validation_metrics,
        "test_ranking": test_metrics,
        "previous_model_test_ranking": previous_metrics,
        "litert_export_status": "Pending conversion; run src/convert_litert.py after training.",
        "note": (
            "Metrics use fabricated presentation data. Users are split before "
            "training, and each target purchase is removed from its profile."
        ),
    }

    print("Train and validation examples:", train_counts, validation_counts)
    print("Best training epoch:", training_summary["best_epoch"])
    print("Validation ranking:", validation_metrics["metrics"])
    print("Held-out test ranking:", test_metrics["metrics"])
    _save_outputs(model, feature_data, report)


if __name__ == "__main__":
    main()
