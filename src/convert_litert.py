"""Convert the current experimental Keras recommender to LiteRT and check parity.

Set SHOPMIND_DATA_DIR and SHOPMIND_OUTPUT_DIR to the dataset/artifact folders
before running. The script compares Keras and LiteRT scores over every available
candidate in the saved user-disjoint test split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter

import recommendation_pipeline as pipeline


BATCH_SIZE = 1024
PARITY_TOLERANCE = 1e-5


def build_test_candidate_inputs():
    products, users, orders, order_items = pipeline.load_data()
    products, users, orders, order_items = pipeline.clean_data(
        products, users, orders, order_items
    )
    products, product_features, _, _ = pipeline.build_product_features(products)
    purchases = pipeline.build_purchase_history(
        users, orders, order_items, products
    )
    train_users, _, test_users, _ = pipeline.split_eligible_users(
        products, purchases
    )

    product_id_to_index = {
        int(product_id): index
        for index, product_id in enumerate(products["id"])
    }
    available_ids = set(
        products.loc[products["stock"] > 0, "id"].astype(int)
    )
    all_blocks = []
    folds = []
    cursor = 0

    for user_id in sorted(test_users):
        user_rows = purchases[purchases["userId"].astype(int) == int(user_id)]
        purchased_ids = set(user_rows["productId"].astype(int)) & set(
            product_id_to_index
        )
        for target_id in sorted(purchased_ids):
            if target_id not in available_ids:
                continue
            profile_rows = user_rows[
                user_rows["productId"].astype(int) != target_id
            ]
            profile = pipeline.build_profile_from_purchase_rows(
                profile_rows,
                product_id_to_index,
                product_features,
            )
            if profile is None:
                continue

            candidates = sorted(available_ids - (purchased_ids - {target_id}))
            candidate_vectors = product_features[
                [product_id_to_index[pid] for pid in candidates]
            ]
            inputs = np.concatenate(
                [
                    np.repeat(profile.reshape(1, -1), len(candidates), axis=0),
                    candidate_vectors,
                ],
                axis=1,
            ).astype(np.float32)
            all_blocks.append(inputs)
            folds.append(
                {
                    "user_id": int(user_id),
                    "target_id": int(target_id),
                    "candidate_ids": candidates,
                    "start": cursor,
                    "stop": cursor + len(candidates),
                }
            )
            cursor += len(candidates)

    if not all_blocks:
        raise RuntimeError("No user-disjoint test candidates were constructed.")
    return np.vstack(all_blocks), folds, len(train_users), len(test_users)


def run_litert(interpreter, inputs):
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    if input_detail["dtype"] != np.float32:
        raise TypeError(f"Expected float32 LiteRT input, got {input_detail['dtype']}")
    if output_detail["dtype"] != np.float32:
        raise TypeError(f"Expected float32 LiteRT output, got {output_detail['dtype']}")

    batch_size = min(BATCH_SIZE, len(inputs))
    interpreter.resize_tensor_input(
        input_detail["index"], [batch_size, inputs.shape[1]], strict=False
    )
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]

    outputs = []
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        actual_count = len(batch)
        if actual_count < batch_size:
            padded = np.zeros((batch_size, inputs.shape[1]), dtype=np.float32)
            padded[:actual_count] = batch
            batch = padded
        interpreter.set_tensor(input_index, batch)
        interpreter.invoke()
        outputs.append(
            interpreter.get_tensor(output_index)[:actual_count].reshape(-1)
        )
    return np.concatenate(outputs)


def main():
    output_dir = pipeline.OUTPUT_DIR
    keras_path = output_dir / "recommendation_model.keras"
    litert_path = output_dir / "recommendation_model.tflite"
    report_path = output_dir / "litert_parity.json"
    if not keras_path.is_file():
        raise FileNotFoundError(f"Keras model not found: {keras_path}")

    model = tf.keras.models.load_model(keras_path)
    keras_input_dimension = int(model.input_shape[-1])
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converted_model = converter.convert()
    litert_path.write_bytes(converted_model)

    inputs, folds, train_user_count, test_user_count = build_test_candidate_inputs()
    if inputs.shape[1] != keras_input_dimension:
        raise ValueError(
            f"Test input width {inputs.shape[1]} does not match Keras width "
            f"{keras_input_dimension}"
        )

    keras_scores = model.predict(inputs, batch_size=BATCH_SIZE, verbose=0).reshape(-1)
    interpreter = Interpreter(model_content=converted_model, num_threads=1)
    interpreter.allocate_tensors()
    litert_scores = run_litert(interpreter, inputs)

    absolute_error = np.abs(keras_scores - litert_scores)
    top5_matches = 0
    top1_matches = 0
    for fold in folds:
        start, stop = fold["start"], fold["stop"]
        candidate_ids = np.asarray(fold["candidate_ids"], dtype=np.int64)
        keras_order = np.lexsort((candidate_ids, -keras_scores[start:stop]))
        litert_order = np.lexsort((candidate_ids, -litert_scores[start:stop]))
        top1_matches += int(keras_order[0] == litert_order[0])
        keras_top5 = candidate_ids[keras_order[:5]].tolist()
        litert_top5 = candidate_ids[litert_order[:5]].tolist()
        top5_matches += int(keras_top5 == litert_top5)

    report = {
        "keras_model": pipeline.portable_path(keras_path),
        "litert_model": pipeline.portable_path(litert_path),
        "input_shape": [None, keras_input_dimension],
        "output_shape": [None, 1],
        "input_dtype": "float32",
        "output_dtype": "float32",
        "test_train_users": int(train_user_count),
        "test_users": int(test_user_count),
        "test_candidate_scores_compared": int(len(inputs)),
        "holdout_folds_compared": int(len(folds)),
        "max_absolute_error": float(np.max(absolute_error)),
        "mean_absolute_error": float(np.mean(absolute_error)),
        "parity_tolerance": PARITY_TOLERANCE,
        "within_tolerance": bool(np.max(absolute_error) <= PARITY_TOLERANCE),
        "top1_rankings_identical": int(top1_matches),
        "top5_rankings_identical": int(top5_matches),
        "ranking_folds": int(len(folds)),
        "model_size_bytes": int(litert_path.stat().st_size),
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if not report["within_tolerance"]:
        raise RuntimeError(
            f"Keras/LiteRT parity failed: max error "
            f"{report['max_absolute_error']:.8g} exceeds "
            f"{PARITY_TOLERANCE:.8g}"
        )


if __name__ == "__main__":
    main()
