"""Project paths and the few settings shared by the scripts."""

import os
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("SHOPMIND_DATA_DIR", PROJECT_DIR / "data" / "synthetic"))
OUTPUT_DIR = Path(os.environ.get("SHOPMIND_OUTPUT_DIR", PROJECT_DIR / "artifacts"))

DATA_FILES = {
    "products": "shopmind_db-query-products.csv",
    "users": "shopmind_db-query-results-users.csv",
    "orders": "shopmind_db-query-results_orders.csv",
    "order_items": "shopmind_db-query-results_order_items.csv",
}

PRODUCT_FEATURE_COUNT = 229
MODEL_INPUT_COUNT = PRODUCT_FEATURE_COUNT * 2
SPLIT_SEED = 42
MODEL_SEED = 46
NEGATIVE_RATIO = 4
TOP_K = 5


def project_path(path: Path) -> str:
    """Use a relative path in reports when a file is inside this project."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return str(path)
