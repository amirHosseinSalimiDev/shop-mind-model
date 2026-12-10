"""Build training examples and compare recommendation ranking methods."""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .config import NEGATIVE_RATIO, SPLIT_SEED, TOP_K
from .features import build_profile


def split_users(products: pd.DataFrame, purchases: pd.DataFrame, seed: int = SPLIT_SEED):
    """Split eligible users into disjoint training, validation, and test groups."""
    known_products = set(products["id"].astype(int))
    eligible = []
    for user_id, rows in purchases.groupby("userId"):
        bought = set(rows["productId"].astype(int)) & known_products
        if len(bought) >= 2:
            eligible.append(int(user_id))

    if len(eligible) < 3:
        raise ValueError("Need at least three users with two completed purchases.")

    shuffled = np.asarray(sorted(eligible), dtype=np.int64)
    np.random.default_rng(seed).shuffle(shuffled)
    test_count = max(1, round(len(shuffled) * 0.15))
    validation_count = max(1, round(len(shuffled) * 0.15))
    train_count = len(shuffled) - test_count - validation_count
    if train_count < 1:
        raise ValueError("Not enough users for train, validation, and test groups.")

    train_end = train_count
    validation_end = train_end + validation_count
    train = set(map(int, shuffled[:train_end]))
    validation = set(map(int, shuffled[train_end:validation_end]))
    test = set(map(int, shuffled[validation_end:]))
    return train, validation, test


def build_training_pairs(
    user_ids: set[int],
    products: pd.DataFrame,
    product_vectors: np.ndarray,
    purchases: pd.DataFrame,
    negative_ratio: int = NEGATIVE_RATIO,
    seed: int = SPLIT_SEED,
):
    """Make positive purchases and sampled unpurchased examples."""
    product_index = {int(product_id): i for i, product_id in enumerate(products["id"])}
    available = set(products.loc[products["stock"] > 0, "id"].astype(int))
    rng = np.random.default_rng(seed)
    inputs, labels = [], []
    users_with_examples = set()

    for user_id in sorted(user_ids):
        rows = purchases[purchases["userId"] == user_id]
        bought = set(rows["productId"].astype(int)) & set(product_index)
        negatives = sorted(available - bought)
        if len(bought) < 2 or not negatives:
            continue

        for target_id in sorted(bought & available):
            history = rows[rows["productId"] != target_id]
            profile = build_profile(history, product_index, product_vectors)
            if profile is None:
                continue

            product_vector = product_vectors[product_index[target_id]]
            inputs.append(np.concatenate([profile, product_vector]))
            labels.append(1.0)
            users_with_examples.add(user_id)

            sample_count = min(len(negatives), max(1, negative_ratio))
            sampled_ids = rng.choice(negatives, size=sample_count, replace=False)
            for negative_id in sampled_ids:
                negative_vector = product_vectors[product_index[int(negative_id)]]
                inputs.append(np.concatenate([profile, negative_vector]))
                labels.append(0.0)

    if not inputs:
        raise ValueError("Could not create any training examples from these users.")

    inputs = np.asarray(inputs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.float32)
    summary = {
        "examples": int(len(labels)),
        "positive_examples": int(np.sum(labels == 1)),
        "negative_examples": int(np.sum(labels == 0)),
        "users": len(users_with_examples),
    }
    return inputs, labels, summary


def candidate_cases(user_ids, products, product_vectors, purchases):
    """Yield every test target with its profile and eligible candidate products."""
    product_index = {int(product_id): i for i, product_id in enumerate(products["id"])}
    available = set(products.loc[products["stock"] > 0, "id"].astype(int))

    for user_id in sorted(user_ids):
        rows = purchases[purchases["userId"] == user_id]
        bought = set(rows["productId"].astype(int)) & set(product_index)
        for target_id in sorted(bought & available):
            history = rows[rows["productId"] != target_id]
            profile = build_profile(history, product_index, product_vectors)
            if profile is None:
                continue

            candidate_ids = sorted(available - (bought - {target_id}))
            indices = [product_index[product_id] for product_id in candidate_ids]
            yield user_id, target_id, candidate_ids, profile, product_vectors[indices]


def _ranking_metrics(ranks: list[int]) -> dict:
    ranks = np.asarray(ranks, dtype=np.int64)
    if not len(ranks):
        return {"folds": 0}
    result = {"folds": int(len(ranks))}
    for k in (5, 10):
        result[f"hit_rate_at_{k}"] = float(np.mean(ranks <= k))
        result[f"ndcg_at_{k}"] = float(
            np.mean(np.where(ranks <= k, 1 / np.log2(ranks + 1), 0))
        )
    result["mrr"] = float(np.mean(1 / ranks))
    result["median_rank"] = float(np.median(ranks))
    return result


def evaluate_ranker(user_ids, train_user_ids, products, product_vectors, purchases, model):
    """Compare content similarity, the neural model, and popularity on holdout users."""
    training_purchases = purchases[purchases["userId"].isin(train_user_ids)]
    popularity = Counter()
    for row in training_purchases.itertuples(index=False):
        popularity[int(row.productId)] += max(int(row.quantity), 0)

    ranks = {name: [] for name in ("content", "neural", "popularity")}
    evaluated_users = set()

    for user_id, target_id, candidate_ids, profile, candidate_vectors in candidate_cases(
        user_ids, products, product_vectors, purchases
    ):
        content_scores = cosine_similarity(profile.reshape(1, -1), candidate_vectors)[0]
        model_inputs = np.concatenate(
            [np.repeat(profile[None, :], len(candidate_ids), axis=0), candidate_vectors],
            axis=1,
        )
        model_scores = model(model_inputs, training=False).numpy().reshape(-1)
        popularity_scores = np.asarray([popularity[product_id] for product_id in candidate_ids])

        for name, scores in (
            ("content", content_scores),
            ("neural", model_scores),
            ("popularity", popularity_scores),
        ):
            order = np.lexsort((candidate_ids, -scores))
            rank = int(np.flatnonzero(np.asarray(candidate_ids)[order] == target_id)[0]) + 1
            ranks[name].append(rank)
        evaluated_users.add(user_id)

    return {
        "users_with_evaluable_profiles": len(evaluated_users),
        "metrics": {name: _ranking_metrics(values) for name, values in ranks.items()},
    }


def recommend_content(user_id, products, product_vectors, purchases, profiles, top_k=TOP_K):
    """Return content recommendations, or popularity for a user without history."""
    bought = set(purchases.loc[purchases["userId"] == user_id, "productId"].astype(int))
    candidates = products[(products["stock"] > 0) & (~products["id"].isin(bought))].copy()
    if candidates.empty:
        return candidates

    if user_id in profiles:
        product_index = {int(product_id): i for i, product_id in enumerate(products["id"])}
        indices = [product_index[int(product_id)] for product_id in candidates["id"]]
        candidates["score"] = cosine_similarity(
            profiles[user_id].reshape(1, -1), product_vectors[indices]
        )[0]
        candidates["score_type"] = "cosine_similarity"
    else:
        counts = purchases.groupby("productId")["quantity"].sum()
        candidates["score"] = candidates["id"].map(lambda product_id: counts.get(product_id, 0))
        maximum = float(candidates["score"].max())
        if maximum > 0:
            candidates["score"] /= maximum
        candidates["score_type"] = "normalized_purchase_popularity"

    return candidates.sort_values(["score", "id"], ascending=[False, True]).head(top_k)
