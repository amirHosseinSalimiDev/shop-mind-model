from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder
from sklearn.metrics.pairwise import cosine_similarity

import tensorflow as tf


# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path(r"C:\Users\AmirHossein\Desktop\model-test-data")
OUTPUT_DIR = Path(r"C:\Users\AmirHossein\Desktop\shop-mind-model")

PRODUCTS_FILE = DATA_DIR / "shopmind_db-query-products.csv"
USERS_FILE = DATA_DIR / "shopmind_db-query-results-users.csv"
ORDERS_FILE = DATA_DIR / "shopmind_db-query-results_orders.csv"
ORDER_ITEMS_FILE = DATA_DIR / "shopmind_db-query-results_order_items.csv"

TOP_K = 5

RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)


# ============================================================
# Utility
# ============================================================

def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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
            return np.zeros_like(values)

        return (
            (values - min_value)
            / (max_value - min_value)
        )

    price_feature = min_max(log_price)

    rating_feature = min_max(
        products["rating"]
    )

    discount_feature = min_max(
        products["discountPercentage"]
    )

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
        feature_names
    )


# ============================================================
# 5. Build purchase history
# ============================================================

def build_purchase_history(
    users,
    orders,
    order_items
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

    return purchases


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

    if user_id not in user_profiles:
        return pd.DataFrame()

    profile = user_profiles[user_id]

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

    candidate_features = product_features[
        candidate_indices
    ]

    scores = cosine_similarity(
        profile.reshape(1, -1),
        candidate_features
    )[0]

    result = products.iloc[
        candidate_indices
    ].copy()

    result["score"] = scores

    result = result.sort_values(
        "score",
        ascending=False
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

            print(
                f"  Product {int(product['id'])} | "
                f"{product['title']} | "
                f"score={product['score']:.4f}"
            )


# ============================================================
# 9. Build ML Dataset
# ============================================================

def build_ml_dataset(
    products,
    product_features,
    purchases,
    user_profiles
):

    print_section("7. Building ML dataset")

    product_id_to_index = {
        int(product_id): index
        for index, product_id
        in enumerate(products["id"])
    }

    X = []
    y = []

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    all_product_ids = set(
        products["id"].astype(int)
    )

    for user_id, user_vector in user_profiles.items():

        purchased_ids = set(
            purchases.loc[
                purchases["userId"] == user_id,
                "productId"
            ].astype(int)
        )

        # ----------------------------------------------------
        # Positive samples
        # ----------------------------------------------------

        for product_id in purchased_ids:

            if product_id not in product_id_to_index:
                continue

            product_index = product_id_to_index[
                product_id
            ]

            product_vector = product_features[
                product_index
            ]

            combined = np.concatenate([
                user_vector,
                product_vector
            ])

            X.append(combined)
            y.append(1.0)

        # ----------------------------------------------------
        # Negative samples
        # ----------------------------------------------------

        negative_ids = list(
            all_product_ids - purchased_ids
        )

        # Number of negatives approximately equal
        # to number of positive examples.
        number_of_negatives = min(
            len(negative_ids),
            max(len(purchased_ids) * 2, 1)
        )

        if number_of_negatives == 0:
            continue

        sampled_negative_ids = rng.choice(
            negative_ids,
            size=number_of_negatives,
            replace=False
        )

        for product_id in sampled_negative_ids:

            product_index = product_id_to_index[
                int(product_id)
            ]

            product_vector = product_features[
                product_index
            ]

            combined = np.concatenate([
                user_vector,
                product_vector
            ])

            X.append(combined)
            y.append(0.0)

    X = np.asarray(
        X,
        dtype=np.float32
    )

    y = np.asarray(
        y,
        dtype=np.float32
    )

    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")

    print(
        f"Positive samples: {np.sum(y == 1)}"
    )

    print(
        f"Negative samples: {np.sum(y == 0)}"
    )

    return X, y


# ============================================================
# 10. Build small neural network
# ============================================================

def build_model(input_dimension):

    print_section("8. Building neural network")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(
            shape=(input_dimension,)
        ),

        tf.keras.layers.Dense(
            64,
            activation="relu"
        ),

        tf.keras.layers.Dropout(
            0.2
        ),

        tf.keras.layers.Dense(
            32,
            activation="relu"
        ),

        tf.keras.layers.Dense(
            1,
            activation="sigmoid"
        )
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="binary_crossentropy",

        metrics=[
            tf.keras.metrics.BinaryAccuracy(
                name="accuracy"
            ),

            tf.keras.metrics.AUC(
                name="auc"
            )
        ]
    )

    model.summary()

    return model


# ============================================================
# 11. Train model
# ============================================================

def train_model(model, X, y):

    print_section("9. Training model")

    # Because dataset is very small, keep validation small.
    history = model.fit(
        X,
        y,
        epochs=50,
        batch_size=16,
        validation_split=0.2,
        shuffle=True,
        verbose=1
    )

    return history


# ============================================================
# 12. Save model
# ============================================================

def save_model(
    model,
    feature_names
):

    print_section("10. Saving model")

    keras_path = (
        OUTPUT_DIR /
        "recommendation_model.keras"
    )

    model.save(
        keras_path
    )

    feature_metadata = {
        "feature_dimension": len(feature_names),
        "feature_names": feature_names
    }

    metadata_path = (
        OUTPUT_DIR /
        "feature_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            feature_metadata,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"Model saved to: {keras_path}"
    )

    print(
        f"Metadata saved to: {metadata_path}"
    )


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
        feature_names
    ) = build_product_features(
        products
    )

    # --------------------------------------------------------
    # Purchase history
    # --------------------------------------------------------

    purchases = build_purchase_history(
        users,
        orders,
        order_items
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
    # ML dataset
    # --------------------------------------------------------

    X, y = build_ml_dataset(
        products,
        product_features,
        purchases,
        user_profiles
    )

    # --------------------------------------------------------
    # Neural network
    # --------------------------------------------------------

    model = build_model(
        input_dimension=X.shape[1]
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    train_model(
        model,
        X,
        y
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_model(
        model,
        feature_names
    )

    print_section("DONE")

    print(
        "Recommendation pipeline completed."
    )


if __name__ == "__main__":
    main()