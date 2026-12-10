# Synthetic dataset and running the pipeline

All users and transactions in `data/synthetic` are fabricated from the 194-product catalog. They are presentation data, not observed customer behavior. The generator uses seed `20260930` and creates 250 users, including cold-start users, users with only pending/cancelled orders, and users with completed purchases.

The pipeline joins order items to valid users, completed orders, and known products. Only completed orders with positive quantities contribute to purchase history. Each product is represented by category, brand, tags, price, rating, and discount features. The resulting 229-value product vectors and user profiles form a 458-value model input.

## Run

```powershell
.\.venv\Scripts\python.exe .\src\generate_synthetic_data.py
.\.venv\Scripts\python.exe .\src\recommendation_pipeline.py
.\.venv\Scripts\python.exe .\src\convert_litert.py
.\.venv\Scripts\python.exe .\src\demo_litert_inference.py --user-id 10026 --top-k 5
```

The training command writes the Keras model, metadata, and ranking report to `artifacts/`. The converter writes a LiteRT model only after its output passes score parity against Keras. Set `SHOPMIND_DATA_DIR` or `SHOPMIND_OUTPUT_DIR` to use different folders.

## Current evaluation

Users are split into separate training, validation, and test groups with seed 42. The final test covers 34 unseen users and 305 held-out purchase folds. The trained model is selected using validation data; test data is used for the final comparison.

| Method | HitRate@5 | NDCG@10 | MRR | Median rank |
|---|---:|---:|---:|---:|
| Retrained interaction model | 0.443 | 0.389 | 0.363 | 12 |
| Content baseline | 0.423 | 0.378 | 0.357 | 14 |
| Previous neural model | 0.354 | 0.277 | 0.243 | 23 |
| Purchase popularity | 0.033 | 0.027 | 0.033 | 80 |

The retrained model has 22,561 parameters and uses two hidden layers (32 and 16 units). LiteRT uses float32 `[batch, 458]` input and `[batch, 1]` output. See `artifacts/recommendation_evaluation.json` and `artifacts/litert_parity.json` for detailed counts and scores.

These results show improvement on this fixed synthetic test. They do not establish performance on real shoppers. A user with no completed-purchase profile should receive a separate non-personalized fallback; do not treat its scores as personalized model output.
