"""Generate a reproducible, clearly synthetic ShopMind CSV dataset.

The product catalog is copied from model-test-data. The remaining CSVs contain
fabricated users and transactions; they must not be interpreted as real behavior.
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT.parent / "model-test-data"
OUTPUT_DIR = SOURCE_DIR / "synthetic-shopmind"
PRODUCTS_FILE = "shopmind_db-query-products.csv"
USERS_FILE = "shopmind_db-query-results-users.csv"
ORDERS_FILE = "shopmind_db-query-results_orders.csv"
ITEMS_FILE = "shopmind_db-query-results_order_items.csv"
SEED = 20260930


def read_products(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def write_csv(path: Path, headers: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=headers, delimiter=";", quoting=csv.QUOTE_ALL,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {out}")

    products_path = SOURCE_DIR / PRODUCTS_FILE
    if not products_path.is_file():
        raise SystemExit(f"Product catalog not found: {products_path}")
    products = read_products(products_path)
    if not products:
        raise SystemExit("Product catalog is empty")

    rng = random.Random(SEED)
    products_by_category: dict[str, list[dict[str, str]]] = {}
    for product in products:
        products_by_category.setdefault(product["category"].strip().lower(), []).append(product)
    categories = sorted(products_by_category)

    # 250 fictitious accounts. IDs deliberately do not overlap with the source data.
    users = [
        {"id": 10000 + i, "username": f"synthetic_user_{i:03d}",
         "createdAt": int((datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=i)).timestamp())}
        for i in range(1, 251)
    ]
    orders: list[dict[str, object]] = []
    items: list[dict[str, object]] = []
    next_order_id = 50001
    next_item_id = 80001
    base_date = datetime(2025, 1, 1, tzinfo=timezone.utc)
    status_counts: Counter[str] = Counter()
    completed_product_counts: Counter[int] = Counter()

    def make_order(user_id: int, status: str, line_count: int, preferred: list[str] | None) -> None:
        nonlocal next_order_id, next_item_id
        order_id = next_order_id
        next_order_id += 1
        day = rng.randrange(0, 620)
        created_at = int((base_date + timedelta(days=day, minutes=rng.randrange(0, 1440))).timestamp())

        if preferred:
            preferred_pool = [p for c in preferred for p in products_by_category.get(c, [])]
        else:
            preferred_pool = []
        pool = preferred_pool if preferred_pool and rng.random() < 0.82 else products
        chosen: list[dict[str, str]] = []
        used: set[str] = set()
        for _ in range(line_count):
            options = [p for p in pool if p["id"] not in used]
            if not options:
                options = [p for p in products if p["id"] not in used]
            if not options:
                break
            product = rng.choice(options)
            chosen.append(product)
            used.add(product["id"])

        # A small share of orders repeat a product on separate lines (duplicate rows).
        if chosen and rng.random() < 0.08:
            chosen.append(rng.choice(chosen))

        total = 0.0
        for product in chosen:
            quantity = rng.choices([1, 2, 3, 4], weights=[70, 20, 8, 2])[0]
            price = float(product["price"] or 0)
            total += quantity * price
            items.append({
                "id": next_item_id, "orderId": order_id, "productId": product["id"],
                "quantity": quantity, "unitPrice": f"{price:.2f}",
            })
            next_item_id += 1
            if status == "COMPLETED":
                completed_product_counts[int(product["id"])] += quantity

        orders.append({
            "id": order_id, "userId": user_id, "totalAmount": f"{total:.2f}",
            "createdAt": created_at, "status": status,
        })
        status_counts[status] += 1

    # Users 1-10 have no orders; 11-20 have only non-completed orders;
    # 21-25 have exactly one completed product (single-item history).
    for i in range(11, 21):
        make_order(10000 + i, "PENDING" if i % 2 else "CANCELLED", 1, None)
    for i in range(21, 26):
        category = categories[(i - 21) % len(categories)]
        make_order(10000 + i, "COMPLETED", 1, [category])

    # 225 users with different preference breadth and repeat-purchase patterns.
    for i in range(26, 251):
        segment = i % 10
        if segment < 5:  # focused on one category
            preferred = [categories[(i * 7) % len(categories)]]
        elif segment < 8:  # two related category interests
            first = (i * 5) % len(categories)
            preferred = [categories[first], categories[(first + 1 + i % 3) % len(categories)]]
        else:  # broad shopper
            preferred = []

        order_count = rng.randint(4, 8)
        for order_no in range(order_count):
            status = rng.choices(
                ["COMPLETED", "CANCELLED", "PENDING"], weights=[82, 10, 8]
            )[0]
            # Ensure users in the multi-purchase cohort have completed history.
            if order_no == 0:
                status = "COMPLETED"
            line_count = rng.randint(1, 4)
            make_order(10000 + i, status, line_count, preferred)

    # Data-quality fixtures for defensive joins/profile building:
    # one completed-order line references a missing product, and one line
    # references a missing order. The pipeline should ignore both safely.
    completed_order_id = next(int(o["id"]) for o in orders if o["status"] == "COMPLETED")
    items.append({
        "id": next_item_id, "orderId": completed_order_id, "productId": 999999,
        "quantity": 1, "unitPrice": "1.00",
    })
    next_item_id += 1
    items.append({
        "id": next_item_id, "orderId": 999999, "productId": products[0]["id"],
        "quantity": 1, "unitPrice": products[0]["price"],
    })

    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(products_path, out / PRODUCTS_FILE)
    write_csv(out / USERS_FILE, ["id", "username", "createdAt"], users)
    write_csv(out / ORDERS_FILE, ["id", "userId", "totalAmount", "createdAt", "status"], orders)
    write_csv(out / ITEMS_FILE, ["id", "orderId", "productId", "quantity", "unitPrice"], items)

    readme = f"""# ShopMind synthetic presentation dataset

All users and transactions in this folder are **fabricated** with seed {SEED}.
They are for a university presentation and pipeline demonstrations only. They
are not customer records and must not be presented as measured customer behavior.

`{PRODUCTS_FILE}` is an unchanged copy of the provided 194-product catalog.
The other CSVs retain the pipeline's semicolon-separated schema.

## Included scenarios

- 250 synthetic user IDs; no names, phone numbers, or passwords.
- Users 10001-10010 have no orders (cold start).
- Users 10011-10020 have only pending/cancelled orders (no valid purchases).
- Users 10021-10025 have one completed product purchase (too little history for holdout evaluation).
- Remaining users have 4-8 orders, with completed, cancelled, and pending statuses.
- Purchase quantities vary; some orders contain duplicate product lines and repeated purchases.
- Preference patterns include single-category, two-category, and broad shoppers.
- Product IDs use the real catalog; no fabricated product metadata is mixed in.
- Two documented integrity fixtures test joins: one line has an unknown product ID,
  and one line references a missing order ID.

The pipeline should count only `COMPLETED` orders when building purchase
history. Most order-item rows link to valid orders and products; two deliberate
exceptions are documented below to exercise defensive joins.

Regenerate reproducibly from the project with:

```powershell
.\\.venv\\Scripts\\python.exe .\\generate_synthetic_data.py
```

Generation summary: {len(users)} users, {len(orders)} orders, {len(items)} order-item rows;
statuses: {dict(status_counts)}.

## Run the existing pipeline on this dataset (PowerShell)

The pipeline supports optional data and output paths. These commands point it
to this synthetic folder and keep generated model files in a separate folder:

```powershell
$env:SHOPMIND_DATA_DIR = "C:\\Users\\AmirHossein\\Desktop\\model-test-data\\synthetic-shopmind"
$env:SHOPMIND_OUTPUT_DIR = "C:\\Users\\AmirHossein\\Desktop\\model-test-data\\synthetic-shopmind\\artifacts"
..\\shop-mind-model\\.venv\\Scripts\\python.exe ..\\shop-mind-model\\recommendation_pipeline.py
```
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(f"Created synthetic dataset: {out}")
    print(f"Products: {len(products)}; users: {len(users)}; orders: {len(orders)}; order items: {len(items)}")
    print(f"Order statuses: {dict(status_counts)}")
    print(f"Completed units across order lines: {sum(completed_product_counts.values())}")


if __name__ == "__main__":
    main()
