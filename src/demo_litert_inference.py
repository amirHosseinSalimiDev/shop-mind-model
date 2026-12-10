"""Print LiteRT recommendations for one synthetic user."""

import argparse
import json
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

from shopmind_recommender.config import OUTPUT_DIR
from shopmind_recommender.data import build_purchase_history, clean_tables, load_tables
from shopmind_recommender.features import build_user_profiles, encode_products
from shopmind_recommender.ranking import recommend_content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", type=int, default=10026)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=OUTPUT_DIR / "recommendation_model.tflite",
    )
    args = parser.parse_args()

    model_path = args.model_path
    metadata_path = model_path.with_name("feature_metadata.json")
    if not model_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("The LiteRT model and its feature_metadata.json must be beside each other.")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    tables = clean_tables(load_tables())
    feature_data = encode_products(tables)
    if feature_data.names != metadata["feature_names"]:
        raise ValueError("Product feature order does not match this model's metadata.")
    if (
        metadata["feature_dimension"] != len(feature_data.names)
        or metadata["model_input_dimension"] != len(feature_data.names) * 2
    ):
        raise ValueError("Metadata dimensions do not match the product feature vectors.")

    purchases = build_purchase_history(tables)
    profiles = build_user_profiles(
        tables.users, feature_data.products, feature_data.vectors, purchases
    )
    profile = profiles.get(args.user_id)
    if profile is None:
        print(f"User {args.user_id} has no completed-purchase profile; showing fallback.")
        recommendations = recommend_content(
            args.user_id, feature_data.products, feature_data.vectors, purchases, profiles, args.top_k
        )
        print(recommendations[["id", "title", "score_type", "score"]].to_string(index=False))
        return

    bought = set(
        purchases.loc[purchases["userId"] == args.user_id, "productId"].astype(int)
    )
    candidates = feature_data.products[
        (feature_data.products["stock"] > 0)
        & (~feature_data.products["id"].isin(bought))
    ]
    product_index = {
        int(product_id): i for i, product_id in enumerate(feature_data.products["id"])
    }

    interpreter = Interpreter(model_path=str(model_path), num_threads=1)
    interpreter.allocate_tensors()
    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]
    if input_info["shape"][-1] != metadata["model_input_dimension"]:
        raise ValueError("The LiteRT input width does not match the 229 + 229 contract.")
    if input_info["dtype"] != np.float32 or output_info["dtype"] != np.float32:
        raise TypeError("The LiteRT model must use float32 tensors.")

    ranked = []
    for row in candidates.itertuples(index=False):
        vector = feature_data.vectors[product_index[int(row.id)]]
        model_input = np.concatenate([profile, vector]).astype(np.float32)[None, :]
        interpreter.set_tensor(input_info["index"], model_input)
        interpreter.invoke()
        score = float(interpreter.get_tensor(output_info["index"])[0][0])
        ranked.append((score, int(row.id), row.title, row.category))
    print(f"LiteRT ranking for user {args.user_id} (scores are not probabilities)")
    for position, (score, product_id, title, category) in enumerate(
        sorted(ranked, key=lambda item: (-item[0], item[1]))[:args.top_k], start=1
    ):
        print(f"{position}. {product_id} | {title} | {category} | {score:.5f}")

    baseline = recommend_content(
        args.user_id,
        feature_data.products,
        feature_data.vectors,
        purchases,
        profiles,
        args.top_k,
    )
    print("\nContent baseline")
    print(baseline[["id", "title", "score_type", "score"]].to_string(index=False))


if __name__ == "__main__":
    main()
