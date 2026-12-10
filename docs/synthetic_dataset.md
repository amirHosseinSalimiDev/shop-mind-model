# ShopMind synthetic presentation dataset

All users and transactions in this folder are **fabricated** with seed 20260930.
They are for a university presentation and pipeline demonstrations only. They
are not customer records and must not be presented as measured customer behavior.

`shopmind_db-query-products.csv` is an unchanged copy of the provided 194-product catalog.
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
.\.venv\Scripts\python.exe .\src\generate_synthetic_data.py
```

Generation summary: 250 users, 1371 orders, 3579 order-item rows;
statuses: {'PENDING': 100, 'CANCELLED': 113, 'COMPLETED': 1158}.

## Run the existing pipeline on this dataset (PowerShell)

The pipeline uses `data/synthetic` as its default input and writes model files to `artifacts`. Both paths can be overridden with environment variables:

```powershell
.\.venv\Scripts\python.exe .\src\recommendation_pipeline.py
```

The corrected pipeline uses user-disjoint train/validation/test splits, excludes each
positive target from its profile, uses early stopping, and compares neural, content,
and popularity ranking on held-out users. It writes:

- `artifacts/recommendation_model.keras`
- `artifacts/feature_metadata.json` (including feature order and exact numeric scaling bounds)
- `artifacts/recommendation_evaluation.json` (splits, training summary, ranking metrics)
- `artifacts/pipeline_run.log`

On the current synthetic dataset, the content baseline ranked above the neural
classifier. Keep the content baseline as the preferred demo ranker; the metrics
are synthetic-data results only.

For users without a valid completed-purchase profile, the demo returns the top
in-stock items by completed-purchase quantity as a cold-start fallback. Printed
scores are labeled by type (`cosine_similarity` or
`normalized_purchase_popularity`). The training pipeline filters completed-order
items that reference products absent from the catalog.

## Convert and verify the experimental model (PowerShell)

Install the LiteRT Python runtime into the project virtual environment, then run
the reproducible converter/parity check from the project directory:

```powershell
.\.venv\Scripts\python.exe -m pip install ai-edge-litert==2.2.0
.\.venv\Scripts\python.exe .\src\convert_litert.py
```

Conversion outputs `recommendation_model.tflite` and `litert_parity.json` in
`artifacts`. The check compares Keras and LiteRT scores and top-five rankings on
all test candidates. This model remains experimental because the content-based
baseline ranked better in the synthetic held-out test.

## Run an example LiteRT inference

From the project directory, this uses synthetic user 10026 and prints the neural
LiteRT model's top five plus the content-baseline top five for comparison:

```powershell
.\.venv\Scripts\python.exe .\src\demo_litert_inference.py --user-id 10026 --top-k 5
```

The script builds the user profile from that user's completed purchases, forms
one 458-value input per available unpurchased candidate, and sorts by LiteRT
score. Use another synthetic ID with `--user-id`; users without a completed
purchase profile receive a message explaining the fallback and are not scored
by the personalized model.
