"""Convert the trained Keras model to LiteRT and check ranking parity."""

import json

import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter

from shopmind_recommender.config import OUTPUT_DIR, SPLIT_SEED, project_path
from shopmind_recommender.data import build_purchase_history, clean_tables, load_tables
from shopmind_recommender.features import encode_products
from shopmind_recommender.ranking import candidate_cases, split_users


BATCH_SIZE = 512
PARITY_TOLERANCE = 1e-5


def make_test_inputs(products, vectors, purchases, test_users):
    """Create the exact user-profile/product pairs used for the held-out test."""
    blocks = []
    folds = []
    cursor = 0

    for user_id, target_id, candidate_ids, profile, candidate_vectors in candidate_cases(
        test_users, products, vectors, purchases
    ):
        inputs = np.concatenate(
            [np.repeat(profile[None, :], len(candidate_ids), axis=0), candidate_vectors],
            axis=1,
        ).astype(np.float32)
        blocks.append(inputs)
        folds.append({
            "target_id": target_id,
            "candidate_ids": candidate_ids,
            "start": cursor,
            "stop": cursor + len(candidate_ids),
        })
        cursor += len(candidate_ids)

    if not blocks:
        raise ValueError("No held-out test examples could be created.")
    return np.vstack(blocks), folds


def predict_litert(interpreter, inputs):
    """Score all rows in small batches, padding only the final short batch."""
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    if input_info["dtype"] != np.float32 or output_info["dtype"] != np.float32:
        raise TypeError("The model must use float32 inputs and outputs.")

    batch_size = min(BATCH_SIZE, len(inputs))
    interpreter.resize_tensor_input(input_info["index"], [batch_size, inputs.shape[1]])
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]

    scores = []
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        count = len(batch)
        if count < batch_size:
            padded = np.zeros((batch_size, inputs.shape[1]), dtype=np.float32)
            padded[:count] = batch
            batch = padded
        interpreter.set_tensor(input_index, batch)
        interpreter.invoke()
        scores.append(interpreter.get_tensor(output_index)[:count].reshape(-1))
    return np.concatenate(scores)


def compare_top_five(keras_scores, lite_scores, folds):
    same_top_one = 0
    same_top_five = 0
    for fold in folds:
        start, stop = fold["start"], fold["stop"]
        ids = np.asarray(fold["candidate_ids"], dtype=np.int64)
        keras_order = np.lexsort((ids, -keras_scores[start:stop]))
        lite_order = np.lexsort((ids, -lite_scores[start:stop]))
        same_top_one += int(keras_order[0] == lite_order[0])
        same_top_five += int(np.array_equal(keras_order[:5], lite_order[:5]))
    return same_top_one, same_top_five


def main():
    model_path = OUTPUT_DIR / "recommendation_model.keras"
    tflite_path = OUTPUT_DIR / "recommendation_model.tflite"
    report_path = OUTPUT_DIR / "litert_parity.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Keras model not found: {model_path}")

    tables = clean_tables(load_tables())
    feature_data = encode_products(tables)
    purchases = build_purchase_history(tables)
    train_users, _, test_users = split_users(feature_data.products, purchases)

    model = tf.keras.models.load_model(model_path)
    inputs, folds = make_test_inputs(
        feature_data.products, feature_data.vectors, purchases, test_users
    )
    if inputs.shape[1] != int(model.input_shape[-1]):
        raise ValueError("Test input width does not match the Keras model.")

    keras_scores = model.predict(inputs, batch_size=BATCH_SIZE, verbose=0).reshape(-1)
    converted = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    interpreter = Interpreter(model_content=converted, num_threads=1)
    interpreter.allocate_tensors()
    lite_scores = predict_litert(interpreter, inputs)

    errors = np.abs(keras_scores - lite_scores)
    same_top_one, same_top_five = compare_top_five(keras_scores, lite_scores, folds)
    report = {
        "keras_model": project_path(model_path),
        "litert_model": project_path(tflite_path),
        "input_shape": [None, int(model.input_shape[-1])],
        "output_shape": [None, 1],
        "input_dtype": "float32",
        "output_dtype": "float32",
        "train_users": len(train_users),
        "test_users": len(test_users),
        "candidate_scores_compared": int(len(inputs)),
        "holdout_folds_compared": len(folds),
        "max_absolute_error": float(errors.max()),
        "mean_absolute_error": float(errors.mean()),
        "parity_tolerance": PARITY_TOLERANCE,
        "within_tolerance": bool(errors.max() <= PARITY_TOLERANCE),
        "top_one_rankings_identical": same_top_one,
        "top_five_rankings_identical": same_top_five,
        "ranking_folds": len(folds),
        "model_size_bytes": len(converted),
    }
    if not report["within_tolerance"]:
        raise RuntimeError("Keras and LiteRT scores differ beyond the allowed tolerance.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tflite_path.write_bytes(converted)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    evaluation_path = OUTPUT_DIR / "recommendation_evaluation.json"
    if evaluation_path.is_file():
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        evaluation["litert_export_status"] = "Converted and parity-checked."
        evaluation_path.write_text(
            json.dumps(evaluation, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
