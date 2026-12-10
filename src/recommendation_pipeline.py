from pathlib import Path
import json
import os
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity

import tensorflow as tf


# ============================================================
# Configuration
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get(
    "SHOPMIND_DATA_DIR", str(PROJECT_DIR / "data" / "synthetic")
))
OUTPUT_DIR = Path(os.environ.get(
    "SHOPMIND_OUTPUT_DIR", str(PROJECT_DIR / "artifacts")
))

PRODUCTS_FILE = DATA_DIR / "shopmind_db-query-products.csv"
USERS_FILE = DATA_DIR / "shopmind_db-query-results-users.csv"
ORDERS_FILE = DATA_DIR / "shopmind_db-query-results_orders.csv"
ORDER_ITEMS_FILE = DATA_DIR / "shopmind_db-query-results_order_items.csv"

TOP_K = 5

RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.keras.utils.set_random_seed(RANDOM_SEED)
tf.config.experimental.enable_op_determinism()


# ============================================================
# Utility
# ============================================================

def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def portable_path(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)


def print_section(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# 1. Load data
# ============================================================

def load_data():

    print_section("1. Loading data")

    products = pd.read_csv(PRODUCTS_FILE, sep=";")
    users = pd.read_csv(USERS_FILE, sep=";")
    orders = pd.read_csv(ORDERS_FILE, sep=";")
    order_items = pd.read_csv(ORDER_ITEMS_FILE, sep=";")

    print(f"Products:    {len(products)}")
    print(f"Users:       {len(users)}")
    print(f"Orders:      {len(orders)}")
    print(f"Order items: {len(order_items)}")

    return products, users, orders, order_items


# ============================================================
# 2. Clean data
# ============================================================

def clean_data(products, users, orders, order_items):

    print_section("2. Cleaning data")

    # Numeric columns
    numeric_product_columns = [
        "id",
        "price",
        "discountPercentage",
        "rating",
        "stock",
    ]

    for column in numeric_product_columns:
        if column in products.columns:
            products[column] = pd.to_numeric(
                products[column],
                errors="coerce"
            )

    users["id"] = pd.to_numeric(users["id"], errors="coerce")
    users["createdAt"] = pd.to_numeric(
        users["createdAt"],
        errors="coerce"
    )

    orders["id"] = pd.to_numeric(
        orders["id"],
        errors="coerce"
    )

    orders["userId"] = pd.to_numeric(
        orders["userId"],
        errors="coerce"
    )

    orders["totalAmount"] = pd.to_numeric(
        orders["totalAmount"],
        errors="coerce"
    )

    orders["createdAt"] = pd.to_numeric(
        orders["createdAt"],
        errors="coerce"
    )

    order_items["id"] = pd.to_numeric(
        order_items["id"],
        errors="coerce"
    )

    order_items["orderId"] = pd.to_numeric(
        order_items["orderId"],
        errors="coerce"
    )

    order_items["productId"] = pd.to_numeric(
        order_items["productId"],
        errors="coerce"
    )

    order_items["quantity"] = pd.to_numeric(
        order_items["quantity"],
        errors="coerce"
    )

    order_items["unitPrice"] = pd.to_numeric(
        order_items["unitPrice"],
        errors="coerce"
    )

    # Remove invalid rows
    products = products.dropna(subset=["id"])
    users = users.dropna(subset=["id"])
    orders = orders.dropna(subset=["id", "userId"])
    order_items = order_items.dropna(
        subset=["orderId", "productId", "quantity"]
    )

    # Convert IDs to int
    products["id"] = products["id"].astype(int)
    users["id"] = users["id"].astype(int)

    orders["id"] = orders["id"].astype(int)
    orders["userId"] = orders["userId"].astype(int)

    order_items["id"] = order_items["id"].astype(int)
    order_items["orderId"] = order_items["orderId"].astype(int)
    order_items["productId"] = order_items["productId"].astype(int)

    # Only completed orders
    orders = orders[
        orders["status"].astype(str).str.upper() == "COMPLETED"
    ].copy()

    # Fill missing product values
    products["category"] = (
        products["category"]
        .fillna("unknown")
        .astype(str)
        .str.lower()
    )

    products["brand"] = (
        products["brand"]
        .fillna("Unknown")
        .astype(str)
    )

    products["tags"] = (
        products["tags"]
        .fillna("[]")
        .astype(str)
    )

    products["title"] = (
        products["title"]
        .fillna("")
        .astype(str)
    )

    products["description"] = (
        products["description"]
        .fillna("")
        .astype(str)
    )

    products["price"] = products["price"].fillna(
        products["price"].median()
    )

    products["rating"] = products["rating"].fillna(
        products["rating"].median()
    )

    products["discountPercentage"] = (
        products["discountPercentage"]
        .fillna(0)
    )

    products["stock"] = products["stock"].fillna(0)

    # Keep positional indices aligned with the feature-matrix rows.
    products = products.reset_index(drop=True)

    print(f"Completed orders: {len(orders)}")

    return products, users, orders, order_items


# ============================================================
# 3. Parse tags
# ============================================================

def parse_tags(value):

    if not isinstance(value, str):
        return []

    value = value.strip()

    if value.startswith("[") and value.endswith("]"):

        try:
            parsed = json.loads(value)

            if isinstance(parsed, list):
                return [
                    str(x).strip().lower()
                    for x in parsed
                ]

        except json.JSONDecodeError:
            pass

    # Fallback
    value = value.replace("[", "")
    value = value.replace("]", "")
    value = value.replace('"', "")
    value = value.replace("'", "")

    if not value:
        return []

    return [
        x.strip().lower()
        for x in value.split(",")
        if x.strip()
    ]


# ============================================================
# 4. Product Feature Engineering
# ============================================================

def build_product_features(products):

    print_section("3. Building product features")

    products = products.copy()

    # --------------------------------------------------------
    # Category
    # --------------------------------------------------------

    category_encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore"
    )

    category_features = category_encoder.fit_transform(
        products[["category"]]
    )

    category_feature_names = [
        f"category_{x}"
        for x in category_encoder.categories_[0]
    ]

    # --------------------------------------------------------
    # Brand
    # --------------------------------------------------------

    # Treat Unknown separately.
    products["brand_clean"] = products["brand"].apply(
        lambda x: "UNKNOWN"
        if str(x).strip().lower() == "unknown"
        else str(x).strip().lower()
    )

    brand_encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore"
    )

    brand_features = brand_encoder.fit_transform(
        products[["brand_clean"]]
    )

    brand_feature_names = [
        f"brand_{x}"
        for x in brand_encoder.categories_[0]
    ]

    # --------------------------------------------------------
    # Tags
    # --------------------------------------------------------

    products["parsed_tags"] = products["tags"].apply(parse_tags)

    tag_encoder = MultiLabelBinarizer()

    tag_features = tag_encoder.fit_transform(
        products["parsed_tags"]
    )

    tag_feature_names = [
        f"tag_{x}"
        for x in tag_encoder.classes_
    ]

    # --------------------------------------------------------
    # Numeric features
    # --------------------------------------------------------

    # log transform because product prices have a huge range.
    log_price = np.log1p(
        products["price"].clip(lower=0)
    )

    # Min-max normalization
    def min_max(values):

        values = np.asarray(values, dtype=np.float32)

        min_value = values.min()
        max_value = values.max()

        if max_value == min_value:
            scaled = np.zeros_like(values)
        else:
            scaled = (
                (values - min_value)
                / (max_value - min_value)
            )

        return scaled, {
            "min": float(min_value),
            "max": float(max_value),
            "constant_feature_uses_zero": bool(max_value == min_value),
        }

    price_feature, price_scaling = min_max(log_price)

    rating_feature, rating_scaling = min_max(
        products["rating"]
    )

    discount_feature, discount_scaling = min_max(
        products["discountPercentage"]
    )

    numeric_preprocessing = {
        "price": {
            "transform": "log1p(max(price, 0))",
            "min_max": price_scaling,
        },
        "rating": {
            "transform": "identity",
            "min_max": rating_scaling,
        },
        "discount": {
            "transform": "identity",
            "min_max": discount_scaling,
        },
    }

    numeric_features = np.column_stack([
        price_feature,
        rating_feature,
        discount_feature
    ])

    numeric_feature_names = [
        "price",
        "rating",
        "discount"
    ]

    # --------------------------------------------------------
    # Combine everything
    # --------------------------------------------------------

    feature_matrix = np.hstack([
        category_features,
        brand_features,
        tag_features,
        numeric_features
    ]).astype(np.float32)

    feature_names = (
        category_feature_names
        + brand_feature_names
        + tag_feature_names
        + numeric_feature_names
    )

    print(f"Product feature dimension: {feature_matrix.shape[1]}")

    print(
        f"Category features: {category_features.shape[1]}"
    )

    print(
        f"Brand features:    {brand_features.shape[1]}"
    )

    print(
        f"Tag features:      {tag_features.shape[1]}"
    )

    print(
        f"Numeric features:  {numeric_features.shape[1]}"
    )

    return (
        products,
        feature_matrix,
        feature_names,
        numeric_preprocessing,
    )


# ============================================================
# 5. Build purchase history
# ============================================================

def build_purchase_history(
    users,
    orders,
    order_items,
    products=None,
):

    print_section("4. Building purchase history")

    purchases = (
        order_items
        .merge(
            orders[
                [
                    "id",
                    "userId",
                    "createdAt"
                ]
            ],
            left_on="orderId",
            right_on="id",
            how="inner",
            suffixes=("", "_order")
        )
    )

    purchases = purchases.rename(
        columns={
            "createdAt": "orderCreatedAt"
        }
    )

    purchases = purchases[
        [
            "userId",
            "orderId",
            "productId",
            "quantity",
            "unitPrice",
            "orderCreatedAt"
        ]
    ]

    # Keep malformed order-item references out of profiles and metrics.
    if products is not None:
        known_product_ids = set(products["id"].astype(int))
        invalid_product_rows = ~purchases["productId"].astype(int).isin(
            known_product_ids
        )
        print(
            f"Order items with unknown product IDs ignored: "
            f"{int(invalid_product_rows.sum())}"
        )
        purchases = purchases.loc[~invalid_product_rows].copy()

    print(
        f"Purchase interactions: {len(purchases)}"
    )

    print(
        f"Unique users with purchases: "
        f"{purchases['userId'].nunique()}"
    )

    print(
        f"Unique purchased products: "
        f"{purchases['productId'].nunique()}"
    )

    return purchases.reset_index(drop=True)


# ============================================================
# 6. Build User Profiles
# ============================================================

def build_user_profiles(
    users,
    products,
    product_features,
    purchases
):

    print_section("5. Building user profiles")

    product_id_to_index = {
        product_id: index
        for index, product_id
        in enumerate(products["id"])
    }

    user_profiles = {}

    for user_id in users["id"]:

        user_purchases = purchases[
            purchases["userId"] == user_id
        ]

        if user_purchases.empty:
            continue

        weighted_vectors = []
        weights = []

        for _, row in user_purchases.iterrows():

            product_id = int(row["productId"])

            if product_id not in product_id_to_index:
                continue

            product_index = product_id_to_index[
                product_id
            ]

            vector = product_features[
                product_index
            ]

            quantity = max(
                float(row["quantity"]),
                1.0
            )

            # Prevent large quantities from dominating.
            weight = np.log1p(quantity)

            weighted_vectors.append(
                vector * weight
            )

            weights.append(weight)

        if not weighted_vectors:
            continue

        profile = (
            np.sum(weighted_vectors, axis=0)
            / np.sum(weights)
        )

        # Normalize profile
        norm = np.linalg.norm(profile)

        if norm > 0:
            profile = profile / norm

        user_profiles[int(user_id)] = (
            profile.astype(np.float32)
        )

    print(
        f"User profiles created: "
        f"{len(user_profiles)}"
    )

    return user_profiles


def build_profile_from_purchase_rows(
    purchase_rows,
    product_id_to_index,
    product_features,
):
    """Build one normalized profile from only the supplied purchase rows."""
    weighted_vectors = []
    weights = []

    for row in purchase_rows.itertuples(index=False):
        product_id = int(row.productId)
        if product_id not in product_id_to_index:
            continue

        quantity = max(float(row.quantity), 1.0)
        weight = np.log1p(quantity)
        weighted_vectors.append(
            product_features[product_id_to_index[product_id]] * weight
        )
        weights.append(weight)

    if not weighted_vectors:
        return None

    profile = np.sum(weighted_vectors, axis=0) / np.sum(weights)
    norm = np.linalg.norm(profile)
    if norm > 0:
        profile = profile / norm
    return profile.astype(np.float32)


# ============================================================
# 7. Baseline Recommendation
# ============================================================

def recommend_baseline(
    user_id,
    products,
    product_features,
    purchases,
    user_profiles,
    top_k=5
):
    purchased_ids = set(
        purchases.loc[
            purchases["userId"] == user_id,
            "productId"
        ].astype(int)
    )

    candidate_indices = []

    for index, row in products.iterrows():

        product_id = int(row["id"])

        # Don't recommend unavailable products
        if row["stock"] <= 0:
            continue

        # Don't recommend already purchased products
        if product_id in purchased_ids:
            continue

        candidate_indices.append(index)

    if not candidate_indices:
        return pd.DataFrame()

    result = products.iloc[
        candidate_indices
    ].copy()

    if user_id not in user_profiles:
        # No completed-purchase profile: use a transparent, non-personalized
        # fallback based only on completed-purchase counts.
        purchase_counts = purchases.groupby("productId")["quantity"].sum()
        result["score"] = result["id"].map(
            lambda product_id: float(purchase_counts.get(int(product_id), 0))
        )
        maximum = float(result["score"].max()) if not result.empty else 0.0
        if maximum > 0:
            result["score"] = result["score"] / maximum
        result["score_type"] = "normalized_purchase_popularity"
    else:
        profile = user_profiles[user_id]
        candidate_features = product_features[candidate_indices]
        result["score"] = cosine_similarity(
            profile.reshape(1, -1),
            candidate_features
        )[0]
        result["score_type"] = "cosine_similarity"

    result = result.sort_values(
        ["score", "id"],
        ascending=[False, True]
    )

    return result.head(top_k)


# ============================================================
# 8. Generate baseline recommendations
# ============================================================

def evaluate_baseline(
    users,
    products,
    product_features,
    purchases,
    user_profiles
):

    print_section("6. Baseline recommendations")

    for user_id in users["id"]:

        recommendations = recommend_baseline(
            user_id=int(user_id),
            products=products,
            product_features=product_features,
            purchases=purchases,
            user_profiles=user_profiles,
            top_k=TOP_K
        )

        print()
        print(f"User {user_id}")

        if recommendations.empty:
            print("  No recommendations")
            continue

        for _, product in recommendations.iterrows():

            score_type = product.get("score_type", "cosine_similarity")

            print(
                f"  Product {int(product['id'])} | "
                f"{product['title']} | "
                f"{score_type}={product['score']:.4f}"
            )


# ============================================================
# 9. User-disjoint, leakage-free training/evaluation data
# ============================================================

def split_eligible_users(products, purchases):
    known_product_ids = set(products["id"].astype(int))
    eligible = []
    for user_id, rows in purchases.groupby("userId"):
        distinct = set(rows["productId"].astype(int)) & known_product_ids
        if len(distinct) >= 2:
            eligible.append(int(user_id))

    rng = np.random.default_rng(RANDOM_SEED)
    eligible = np.asarray(sorted(eligible), dtype=np.int64)
    rng.shuffle(eligible)

    if len(eligible) < 3:
        raise ValueError(
            "At least three users with two distinct completed purchases "
            "are required for a user-disjoint train/validation/test split."
        )

    test_count = max(1, int(round(len(eligible) * 0.15)))
    validation_count = max(1, int(round(len(eligible) * 0.15)))
    train_count = len(eligible) - test_count - validation_count
    if train_count < 1:
        raise ValueError("Not enough eligible users for three disjoint splits.")

    train = set(map(int, eligible[:train_count]))
    validation = set(map(int, eligible[train_count:train_count + validation_count]))
    test = set(map(int, eligible[train_count + validation_count:]))
    return train, validation, test, len(eligible)


def build_pair_dataset(
    user_ids,
    products,
    product_features,
    purchases,
    negative_ratio=2,
    seed=RANDOM_SEED,
):
    """Create positive/negative pairs with the target removed from its profile."""
    product_id_to_index = {
        int(product_id): index
        for index, product_id in enumerate(products["id"])
    }
    available_ids = set(
        products.loc[products["stock"] > 0, "id"].astype(int)
    )
    rng = np.random.default_rng(seed)
    X = []
    y = []
    users_with_pairs = set()

    for user_id in sorted(user_ids):
        user_rows = purchases[purchases["userId"].astype(int) == int(user_id)]
        purchased_ids = set(user_rows["productId"].astype(int)) & set(product_id_to_index)
        if len(purchased_ids) < 2:
            continue
        negative_pool = sorted(available_ids - purchased_ids)
        if not negative_pool:
            continue

        for target_id in sorted(purchased_ids):
            if target_id not in available_ids:
                continue
            profile_rows = user_rows[
                user_rows["productId"].astype(int) != target_id
            ]
            profile = build_profile_from_purchase_rows(
                profile_rows,
                product_id_to_index,
                product_features,
            )
            if profile is None:
                continue

            target_vector = product_features[product_id_to_index[target_id]]
            X.append(np.concatenate([profile, target_vector]))
            y.append(1.0)
            users_with_pairs.add(int(user_id))

            sample_size = min(
                len(negative_pool),
                max(1, negative_ratio),
            )
            sampled = rng.choice(
                negative_pool,
                size=sample_size,
                replace=False,
            )
            for negative_id in sampled:
                negative_vector = product_features[
                    product_id_to_index[int(negative_id)]
                ]
                X.append(np.concatenate([profile, negative_vector]))
                y.append(0.0)

    if not X:
        raise ValueError("No positive/negative pairs could be built for this split.")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    return X, y, {
        "pair_count": int(len(y)),
        "positive_count": int(np.sum(y == 1)),
        "negative_count": int(np.sum(y == 0)),
        "users_with_pairs": int(len(users_with_pairs)),
    }


# ============================================================
# 10. Compact regularized neural network
# ============================================================

def build_model(input_dimension):
    print_section("8. Building compact neural network")
    regularizer = tf.keras.regularizers.l2(1e-4)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dimension,)),
        tf.keras.layers.Dense(
            32, activation="relu", kernel_regularizer=regularizer
        ),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(
            16, activation="relu", kernel_regularizer=regularizer
        ),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    model.summary()
    return model


# ============================================================
# 11. Train with user-disjoint validation and early stopping
# ============================================================

def train_model(model, X_train, y_train, X_validation, y_validation):
    print_section("9. Training with held-out validation users")
    callback = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        min_delta=0.0005,
        restore_best_weights=True,
    )
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_validation, y_validation),
        epochs=80,
        batch_size=32,
        shuffle=True,
        callbacks=[callback],
        verbose=1,
    )
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
    return {
        "epochs_run": int(len(history.history["loss"])),
        "best_epoch": best_epoch,
        "best_validation_loss": float(np.min(history.history["val_loss"])),
        "best_validation_auc": float(history.history["val_auc"][best_epoch - 1]),
        "best_validation_accuracy": float(
            history.history["val_accuracy"][best_epoch - 1]
        ),
    }


def metric_summary(ranks):
    ranks = np.asarray(ranks, dtype=np.int64)
    if ranks.size == 0:
        return {"folds": 0}
    summary = {"folds": int(ranks.size)}
    for k in (5, 10):
        summary[f"hit_rate_at_{k}"] = float(np.mean(ranks <= k))
        summary[f"ndcg_at_{k}"] = float(
            np.mean(np.where(ranks <= k, 1.0 / np.log2(ranks + 1), 0.0))
        )
    summary["mrr"] = float(np.mean(1.0 / ranks))
    summary["median_rank"] = float(np.median(ranks))
    return summary


def evaluate_test_rankings(
    test_user_ids,
    train_user_ids,
    products,
    product_features,
    purchases,
    model,
):
    """Evaluate on unseen users, rebuilding each profile without its target."""
    product_id_to_index = {
        int(product_id): index
        for index, product_id in enumerate(products["id"])
    }
    available = products[products["stock"] > 0].copy()
    available_ids = set(available["id"].astype(int))
    train_purchases = purchases[
        purchases["userId"].astype(int).isin(train_user_ids)
    ]
    popularity = Counter()
    for row in train_purchases.itertuples(index=False):
        popularity[int(row.productId)] += max(int(row.quantity), 0)

    ranks = {"content": [], "neural": [], "popularity": []}
    evaluated_users = set()
    out_of_stock_targets = 0

    for user_id in sorted(test_user_ids):
        rows = purchases[purchases["userId"].astype(int) == int(user_id)]
        purchased_ids = set(rows["productId"].astype(int)) & set(product_id_to_index)
        if len(purchased_ids) < 2:
            continue

        for target_id in sorted(purchased_ids):
            if target_id not in available_ids:
                out_of_stock_targets += 1
                continue

            profile_rows = rows[rows["productId"].astype(int) != target_id]
            profile = build_profile_from_purchase_rows(
                profile_rows,
                product_id_to_index,
                product_features,
            )
            if profile is None:
                continue

            already_bought = purchased_ids - {target_id}
            candidate_ids = sorted(available_ids - already_bought)
            candidate_indices = [product_id_to_index[pid] for pid in candidate_ids]
            candidate_vectors = product_features[candidate_indices]

            content_scores = cosine_similarity(
                profile.reshape(1, -1), candidate_vectors
            )[0]
            content_order = np.lexsort((candidate_ids, -content_scores))
            content_ranked = [candidate_ids[i] for i in content_order]
            ranks["content"].append(content_ranked.index(target_id) + 1)

            pair_inputs = np.concatenate(
                [np.repeat(profile.reshape(1, -1), len(candidate_ids), axis=0), candidate_vectors],
                axis=1,
            ).astype(np.float32)
            neural_scores = model(pair_inputs, training=False).numpy().reshape(-1)
            neural_order = np.lexsort((candidate_ids, -neural_scores))
            neural_ranked = [candidate_ids[i] for i in neural_order]
            ranks["neural"].append(neural_ranked.index(target_id) + 1)

            pop_scores = np.asarray(
                [popularity.get(pid, 0) for pid in candidate_ids], dtype=np.int64
            )
            pop_order = np.lexsort((candidate_ids, -pop_scores))
            pop_ranked = [candidate_ids[i] for i in pop_order]
            ranks["popularity"].append(pop_ranked.index(target_id) + 1)
            evaluated_users.add(int(user_id))

    return {
        "test_users_with_evaluable_profiles": len(evaluated_users),
        "out_of_stock_holdout_targets": out_of_stock_targets,
        "metrics": {
            name: metric_summary(values) for name, values in ranks.items()
        },
    }


# ============================================================
# 12. Save model, feature contract, and evaluation report
# ============================================================

def save_model(model, feature_names, numeric_preprocessing, run_summary):
    print_section("10. Saving model and evaluation")
    keras_path = OUTPUT_DIR / "recommendation_model.keras"
    model.save(keras_path)

    product_dimension = len(feature_names)
    feature_metadata = {
        "feature_dimension": product_dimension,
        "feature_names": feature_names,
        "model_input_dimension": product_dimension * 2,
        "model_input_contract": (
            "concatenate(user_profile, candidate_product_features)"
        ),
        "model_output": "sigmoid candidate relevance score; not a purchase probability",
        "numeric_preprocessing": numeric_preprocessing,
    }
    metadata_path = OUTPUT_DIR / "feature_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(feature_metadata, file, indent=2, ensure_ascii=False)

    evaluation_path = OUTPUT_DIR / "recommendation_evaluation.json"
    with evaluation_path.open("w", encoding="utf-8") as file:
        json.dump(run_summary, file, indent=2, ensure_ascii=False)

    print(f"Model saved to: {keras_path}")
    print(f"Metadata saved to: {metadata_path}")
    print(f"Evaluation saved to: {evaluation_path}")


# ============================================================
# 13. Main
# ============================================================

def main():

    ensure_output_dir()

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    (
        products,
        users,
        orders,
        order_items
    ) = load_data()

    # --------------------------------------------------------
    # Clean
    # --------------------------------------------------------

    (
        products,
        users,
        orders,
        order_items
    ) = clean_data(
        products,
        users,
        orders,
        order_items
    )

    # --------------------------------------------------------
    # Product features
    # --------------------------------------------------------

    (
        products,
        product_features,
        feature_names,
        numeric_preprocessing,
    ) = build_product_features(
        products
    )

    # --------------------------------------------------------
    # Purchase history
    # --------------------------------------------------------

    purchases = build_purchase_history(
        users,
        orders,
        order_items,
        products,
    )

    # --------------------------------------------------------
    # User profiles
    # --------------------------------------------------------

    user_profiles = build_user_profiles(
        users,
        products,
        product_features,
        purchases
    )

    # --------------------------------------------------------
    # Baseline
    # --------------------------------------------------------

    evaluate_baseline(
        users,
        products,
        product_features,
        purchases,
        user_profiles
    )

    # --------------------------------------------------------
    # User-disjoint data split; remove each positive target from its profile.
    # --------------------------------------------------------

    train_users, validation_users, test_users, eligible_user_count = (
        split_eligible_users(products, purchases)
    )
    print_section("7. Creating user-disjoint training data")
    print(
        f"Eligible users: {eligible_user_count}; "
        f"train={len(train_users)}, validation={len(validation_users)}, "
        f"test={len(test_users)}"
    )

    X_train, y_train, train_counts = build_pair_dataset(
        train_users,
        products,
        product_features,
        purchases,
        seed=RANDOM_SEED,
    )
    X_validation, y_validation, validation_counts = build_pair_dataset(
        validation_users,
        products,
        product_features,
        purchases,
        seed=RANDOM_SEED + 1,
    )
    print(f"Training pairs: {train_counts}")
    print(f"Validation pairs: {validation_counts}")

    # --------------------------------------------------------
    # Train and evaluate on unseen users
    # --------------------------------------------------------

    model = build_model(input_dimension=X_train.shape[1])
    training_summary = train_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
    )
    test_summary = evaluate_test_rankings(
        test_users,
        train_users,
        products,
        product_features,
        purchases,
        model,
    )

    run_summary = {
        "dataset_dir": portable_path(DATA_DIR),
        "seed": RANDOM_SEED,
        "products": int(len(products)),
        "users": int(len(users)),
        "completed_orders": int(len(orders)),
        "valid_completed_interactions": int(len(purchases)),
        "eligible_users": int(eligible_user_count),
        "user_split": {
            "train": sorted(train_users),
            "validation": sorted(validation_users),
            "test": sorted(test_users),
        },
        "training_pairs": train_counts,
        "validation_pairs": validation_counts,
        "training": training_summary,
        "test_ranking": test_summary,
        "model_parameters": int(model.count_params()),
        "note": (
            "Synthetic-data evaluation only. Model and content metrics use "
            "held-out users; each target product is excluded from its profile."
        ),
    }

    print_section("10. Held-out-user ranking comparison")
    for method, metrics in test_summary["metrics"].items():
        print(
            f"{method}: HitRate@5={metrics['hit_rate_at_5']:.3f}, "
            f"HitRate@10={metrics['hit_rate_at_10']:.3f}, "
            f"NDCG@10={metrics['ndcg_at_10']:.3f}, "
            f"MRR={metrics['mrr']:.3f}, folds={metrics['folds']}"
        )
    print(
        f"Test users with evaluable profiles: "
        f"{test_summary['test_users_with_evaluable_profiles']}; "
        f"out-of-stock holdout targets excluded: "
        f"{test_summary['out_of_stock_holdout_targets']}"
    )

    # --------------------------------------------------------
    # Save candidate model and reproducibility metadata
    # --------------------------------------------------------

    save_model(
        model,
        feature_names,
        numeric_preprocessing,
        run_summary,
    )

    print_section("DONE")

    print(
        "Recommendation pipeline completed."
    )


if __name__ == "__main__":
    main()
