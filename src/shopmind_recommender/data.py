"""Load and clean the four ShopMind CSV files."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import DATA_DIR, DATA_FILES


@dataclass
class Tables:
    products: pd.DataFrame
    users: pd.DataFrame
    orders: pd.DataFrame
    order_items: pd.DataFrame


def load_tables(directory: Path = DATA_DIR) -> Tables:
    """Read semicolon-separated CSV files from one folder."""
    missing = [name for name in DATA_FILES.values() if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing data files in {directory}: {', '.join(missing)}")

    tables = {
        key: pd.read_csv(directory / filename, sep=";", encoding="utf-8-sig")
        for key, filename in DATA_FILES.items()
    }
    return Tables(**tables)


def _to_number(frame: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")


def clean_tables(tables: Tables) -> Tables:
    """Remove broken rows and fill optional product fields with safe defaults."""
    products = tables.products.copy()
    users = tables.users.copy()
    orders = tables.orders.copy()
    items = tables.order_items.copy()

    _to_number(products, ["id", "price", "discountPercentage", "rating", "stock"])
    _to_number(users, ["id"])
    _to_number(orders, ["id", "userId", "createdAt", "totalAmount"])
    _to_number(items, ["id", "orderId", "productId", "quantity", "unitPrice"])

    products = products.dropna(subset=["id"]).copy()
    users = users.dropna(subset=["id"]).copy()
    orders = orders.dropna(subset=["id", "userId"]).copy()
    items = items.dropna(subset=["orderId", "productId", "quantity"]).copy()

    for frame, columns in (
        (products, ["id"]),
        (users, ["id"]),
        (orders, ["id", "userId"]),
        (items, ["id", "orderId", "productId"]),
    ):
        for column in columns:
            if column in frame:
                frame[column] = frame[column].astype(int)

    orders = orders[orders["status"].astype(str).str.upper() == "COMPLETED"].copy()
    items = items[items["quantity"] > 0].copy()

    products["category"] = products["category"].fillna("unknown").astype(str).str.lower().str.strip()
    products["brand"] = products["brand"].fillna("Unknown").astype(str).str.strip()
    products["tags"] = products["tags"].fillna("[]").astype(str)
    products["title"] = products["title"].fillna("").astype(str)
    products["description"] = products["description"].fillna("").astype(str)

    for column, default in (("price", 0), ("rating", 0), ("discountPercentage", 0), ("stock", 0)):
        median = products[column].median()
        products[column] = products[column].fillna(median if pd.notna(median) else default)

    return Tables(
        products=products.reset_index(drop=True),
        users=users.reset_index(drop=True),
        orders=orders.reset_index(drop=True),
        order_items=items.reset_index(drop=True),
    )


def build_purchase_history(tables: Tables) -> pd.DataFrame:
    """Join order lines to completed orders and known products/users."""
    completed_orders = tables.orders[
        tables.orders["userId"].isin(tables.users["id"])
    ]
    purchases = tables.order_items.merge(
        completed_orders[["id", "userId", "createdAt"]],
        left_on="orderId",
        right_on="id",
        how="inner",
        suffixes=("", "_order"),
    )
    known_products = set(tables.products["id"].astype(int))
    purchases = purchases[purchases["productId"].isin(known_products)]
    return purchases[["userId", "orderId", "productId", "quantity", "unitPrice", "createdAt"]].rename(
        columns={"createdAt": "orderCreatedAt"}
    ).reset_index(drop=True)
