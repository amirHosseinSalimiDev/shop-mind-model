# ShopMind recommendation model

A small, learnable Python project for training and exporting an on-device product ranker. The current data is synthetic, so its scores demonstrate the pipeline and do not predict real customer behavior.

## Project map

- `src/shopmind_recommender/config.py`: shared paths and fixed feature/model sizes.
- `data.py`: reads CSV tables, removes invalid rows, and keeps completed purchases.
- `features.py`: encodes products as 229 values and builds purchase profiles.
- `ranking.py`: makes train examples and compares ranking methods.
- `training.py`: builds, trains, evaluates, and saves the model.
- `src/recommendation_pipeline.py`: small command-line entry point for training.
- `src/convert_litert.py`: converts Keras to LiteRT and checks score/ranking parity.
- `src/demo_litert_inference.py`: prints model and content-baseline recommendations.
- `src/generate_synthetic_data.py`: regenerates fabricated users and transactions.
- `artifacts/`: current model, feature contract, and evaluation reports.
- `artifacts/runs/synthetic-shopmind/`: preserved artifacts from the earlier project version.
- `docs/`: data, model, and Android integration guides.

## Run

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe .\src\recommendation_pipeline.py
.\.venv\Scripts\python.exe .\src\convert_litert.py
.\.venv\Scripts\python.exe .\src\demo_litert_inference.py --user-id 10026 --top-k 5
```

Training reads `data/synthetic` and writes to `artifacts`. `SHOPMIND_DATA_DIR` and `SHOPMIND_OUTPUT_DIR` can point to other folders. To recreate the fabricated CSVs, run `.\.venv\Scripts\python.exe .\src\generate_synthetic_data.py`.

## Model contract and latest result

Each product and user profile has 229 float values. LiteRT input is `[user profile (229), candidate product (229)]`, for 458 float32 values; output is a relevance score, not a purchase probability. Metadata defines feature order and numeric scaling.

On the fixed held-out synthetic split (34 unseen users, 305 ranking folds), the retrained interaction model reached NDCG@10 0.389 and HitRate@5 0.443. The previous model reached 0.277 and 0.354 on the same split; the content baseline reached 0.378 and 0.423. LiteRT conversion matched Keras within `1.79e-7`, with identical top-1 and top-5 rankings across all 305 folds. See `artifacts/recommendation_evaluation.json` and `artifacts/litert_parity.json` for full results.

The Android app still has the previous `.tflite` asset. Copy the newly exported `artifacts/recommendation_model.tflite` to `ShopMind/app/src/main/assets/recommendation_model.tflite` when updating the app. The feature metadata contract has not changed.
