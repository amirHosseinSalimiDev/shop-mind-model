# ShopMind recommendation demo ? synthetic data

All users and transactions are fabricated for a university presentation. This demo explains pipeline behavior and does not measure real customer preferences.

## How it works

The pipeline uses completed purchases to build a normalized 229-value user profile. Each product has a 229-value vector from category, brand, tags, and normalized numeric fields. The model receives the user profile followed by one candidate product, for 458 float32 values, and returns a ranking score. It excludes unavailable and previously purchased products.

The content-based baseline remains available for comparison. Users without a completed-purchase profile do not receive personalized model inference; the demo can show a separate popularity fallback.

## Held-out ranking results

Users were split into train, validation, and test groups by user, using seed 42. The final test has 34 unseen users and 305 target-purchase folds. Each target was removed from its user's profile before ranking.

| Method | Hit Rate@5 | Hit Rate@10 | NDCG@10 | MRR | Median rank |
|---|---:|---:|---:|---:|---:|
| Retrained interaction model | 44.3% | 49.5% | 0.389 | 0.363 | 12 |
| Content similarity | 42.3% | 47.9% | 0.378 | 0.357 | 14 |
| Previous neural model | 35.4% | 42.3% | 0.277 | 0.243 | 23 |
| Purchase popularity | 3.3% | 6.2% | 0.027 | 0.033 | 80 |

The new model has 22,561 parameters. It was chosen using validation ranking, then evaluated on the held-out test. Its improvement is limited to this fixed synthetic experiment and should not be presented as a claim about real shoppers.

## LiteRT conversion

The new float32 LiteRT model is 96,312 bytes. Across 55,164 candidate scores in 305 test folds, the maximum score difference from Keras was `1.79e-7` (tolerance `1e-5`). Top-1 and ordered top-5 were identical in all folds. Conversion preserves the model's output; it does not improve ranking quality by itself.

## Run the demo

```powershell
.\.venv\Scripts\python.exe .\src\demo_litert_inference.py --user-id 10026 --top-k 5
```

The output shows LiteRT recommendations and a content baseline for comparison. The complete report is in `artifacts/recommendation_evaluation.json`; conversion details are in `artifacts/litert_parity.json`.
