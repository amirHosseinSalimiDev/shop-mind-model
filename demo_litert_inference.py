"""Run one synthetic user's candidate products through the LiteRT model.

By default this uses synthetic user 10026 and the model under
model-test-data/synthetic-shopmind/artifacts. Override SHOPMIND_DATA_DIR,
SHOPMIND_OUTPUT_DIR or pass --model-path when needed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

import recommendation_pipeline as pipeline


def main():
    default_model_dir = Path(
        os.environ.get(
            "SHOPMIND_OUTPUT_DIR",
            str(pipeline.DATA_DIR / "artifacts"),
        )
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", type=int, default=10026)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=default_model_dir / "recommendation_model.tflite",
    )
    args = parser.parse_args()

    model_path = args.model_path.resolve()
    metadata_path = model_path.with_name("feature_metadata.json")
    if not model_path.is_file():
        raise FileNotFoundError(f"LiteRT model not found: {model_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Feature metadata not found: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    product_dimension = int(metadata["feature_dimension"])
    if product_dimension != len(metadata["feature_names"]):
        raise ValueError("Metadata feature dimension and feature names disagree.")

    products, users, orders, order_items = pipeline.load_data()
    products, users, orders, order_items = pipeline.clean_data(
        products, users, orders, order_items
    )
    products, product_features, feature_names, _ = (
        pipeline.build_product_features(products)
    )
    if feature_names != metadata["feature_names"]:
        raise ValueError(
            "Current product feature order does not match the model metadata."
        )

    purchases = pipeline.build_purchase_history(
        users, orders, order_items, products
    )
    profiles = pipeline.build_user_profiles(
        users, products, product_features, purchases
    )
    if args.user_id not in profiles:
        print(
            f"User {args.user_id} has no valid completed-purchase profile. "
            "Use the non-personalized popularity fallback; LiteRT was not run."
        )
        return

    purchased_ids = set(
        purchases.loc[
            purchases["userId"].astype(int) == args.user_id,
            "productId",
        ].astype(int)
    )
    candidates = products[
        (products["stock"] > 0)
        & (~products["id"].astype(int).isin(purchased_ids))
    ].copy()
    product_id_to_index = {
        int(product_id): index
        for index, product_id in enumerate(products["id"])
    }

    interpreter = Interpreter(model_path=str(model_path), num_threads=1)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    expected_input_dimension = product_dimension * 2
    if input_detail["shape"][-1] != expected_input_dimension:
        raise ValueError(
            f"Model expects {input_detail['shape'][-1]} values, metadata implies "
            f"{expected_input_dimension}."
        )
    if input_detail["dtype"] != np.float32:
        raise TypeError(f"Expected float32 model input, got {input_detail['dtype']}")

    profile = profiles[args.user_id]
    scored = []
    for row in candidates.itertuples(index=False):
        product_id = int(row.id)
        product_vector = product_features[product_id_to_index[product_id]]
        model_input = np.concatenate([profile, product_vector]).astype(np.float32)
        interpreter.set_tensor(
            input_detail["index"], model_input.reshape(1, -1)
        )
        interpreter.invoke()
        score = float(
            interpreter.get_tensor(output_detail["index"])[0][0]
        )
        scored.append((score, product_id, row.title, row.category))

    scored.sort(key=lambda item: (-item[0], item[1]))
    print(f"\nLiteRT recommendations for user {args.user_id}")
    print("Score is a ranking score, not a purchase probability.")
    for rank, (score, product_id, title, category) in enumerate(
        scored[:args.top_k], start=1
    ):
        print(
            f"{rank}. product={product_id} | {title} | {category} | "
            f"score={score:.6f}"
        )

    baseline = pipeline.recommend_baseline(
        args.user_id,
        products,
        product_features,
        purchases,
        profiles,
        top_k=args.top_k,
    )
    print(f"\nContent baseline comparison for user {args.user_id}")
    for rank, row in enumerate(baseline.itertuples(index=False), start=1):
        print(
            f"{rank}. product={int(row.id)} | {row.title} | {row.category} | "
            f"similarity={float(row.score):.6f}"
        )


if __name__ == "__main__":
    main()
