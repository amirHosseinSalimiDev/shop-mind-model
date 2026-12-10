"""Turn product rows and purchases into vectors the model can use."""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder

from .config import PRODUCT_FEATURE_COUNT
from .data import Tables


@dataclass
class ProductFeatures:
    products: pd.DataFrame
    vectors: np.ndarray
    names: list[str]
    numeric_preprocessing: dict


def parse_tags(value: str) -> list[str]:
    """Read the catalog's JSON tag list, with a simple comma-list fallback."""
    value = str(value).strip()
    try:
        tags = json.loads(value)
        if isinstance(tags, list):
            return [str(tag).strip().lower() for tag in tags if str(tag).strip()]
    except json.JSONDecodeError:
        pass

    value = value.strip("[]")
    return [tag.strip().strip("\"'").lower() for tag in value.split(",") if tag.strip()]


def _min_max(values: np.ndarray) -> tuple[np.ndarray, dict]:
    values = np.asarray(values, dtype=np.float32)
    low, high = float(values.min()), float(values.max())
    if high == low:
        scaled = np.zeros_like(values)
    else:
        scaled = (values - low) / (high - low)
    return scaled, {"min": low, "max": high, "constant_feature_uses_zero": high == low}


def encode_products(tables: Tables) -> ProductFeatures:
    """Create category, brand, tag, and numeric features in a stable order."""
    products = tables.products.copy()

    category_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    category_vectors = category_encoder.fit_transform(products[["category"]])
    category_names = [f"category_{name}" for name in category_encoder.categories_[0]]

    products["brand_clean"] = products["brand"].map(
        lambda brand: "UNKNOWN" if brand.strip().lower() == "unknown" else brand.strip().lower()
    )
    brand_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    brand_vectors = brand_encoder.fit_transform(products[["brand_clean"]])
    brand_names = [f"brand_{name}" for name in brand_encoder.categories_[0]]

    products["parsed_tags"] = products["tags"].map(parse_tags)
    tag_encoder = MultiLabelBinarizer()
    tag_vectors = tag_encoder.fit_transform(products["parsed_tags"])
    tag_names = [f"tag_{name}" for name in tag_encoder.classes_]

    log_price = np.log1p(products["price"].clip(lower=0))
    price, price_bounds = _min_max(log_price)
    rating, rating_bounds = _min_max(products["rating"])
    discount, discount_bounds = _min_max(products["discountPercentage"])
    numeric_vectors = np.column_stack([price, rating, discount])

    vectors = np.hstack(
        [category_vectors, brand_vectors, tag_vectors, numeric_vectors]
    ).astype(np.float32)
    names = category_names + brand_names + tag_names + ["price", "rating", "discount"]

    if vectors.shape[1] != PRODUCT_FEATURE_COUNT:
        raise ValueError(
            f"Expected {PRODUCT_FEATURE_COUNT} product features, got {vectors.shape[1]}"
        )

    preprocessing = {
        "price": {"transform": "log1p(max(price, 0))", "min_max": price_bounds},
        "rating": {"transform": "identity", "min_max": rating_bounds},
        "discount": {"transform": "identity", "min_max": discount_bounds},
    }
    return ProductFeatures(products, vectors, names, preprocessing)


def build_profile(purchase_rows: pd.DataFrame, product_index: dict, product_vectors: np.ndarray):
    """Build a normalized profile, leaving an optional target purchase out."""
    weighted_vectors = []
    weights = []
    for row in purchase_rows.itertuples(index=False):
        product_id = int(row.productId)
        quantity = max(float(row.quantity), 1.0)
        if product_id not in product_index:
            continue
        weight = np.log1p(quantity)
        weighted_vectors.append(product_vectors[product_index[product_id]] * weight)
        weights.append(weight)

    if not weights:
        return None

    profile = np.sum(weighted_vectors, axis=0) / np.sum(weights)
    length = np.linalg.norm(profile)
    if length > 0:
        profile = profile / length
    return profile.astype(np.float32)


def build_user_profiles(users: pd.DataFrame, products: pd.DataFrame, vectors: np.ndarray, purchases: pd.DataFrame) -> dict:
    product_index = {int(product_id): i for i, product_id in enumerate(products["id"])}
    profiles = {}
    for user_id in users["id"].astype(int):
        rows = purchases[purchases["userId"] == user_id]
        profile = build_profile(rows, product_index, vectors)
        if profile is not None:
            profiles[user_id] = profile
    return profiles
