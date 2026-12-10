# ShopMind Recommendation Model

This repository contains the recommendation model code, its data, generated model artifacts, and implementation documents in one place.

## Project layout

- `src/` contains the data generator, training/evaluation pipeline, LiteRT converter, and inference demo.
- `tools/` contains small manual inspection utilities.
- `data/source/` contains the original CSV exports. The product catalog is used to generate the synthetic dataset; the other source exports are retained for reference.
- `data/synthetic/` contains the fabricated users and transactions used by the current pipeline. These are presentation/demo data, not observed customer behavior.
- `artifacts/` contains the model and reports used by the project. `artifacts/runs/synthetic-shopmind/` preserves the separate output set that came with the former `model-test-data` folder; files there differ from the current artifacts in some cases.
- `docs/` contains the model specification, Android handoff, Persian implementation explanation, and synthetic demo notes.

## Run from the project root

Use the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe .\src\recommendation_pipeline.py
.\.venv\Scripts\python.exe .\src\convert_litert.py
.\.venv\Scripts\python.exe .\src\demo_litert_inference.py --user-id 10026 --top-k 5
```

The pipeline reads `data/synthetic/` and writes to `artifacts/` by default. Set `SHOPMIND_DATA_DIR` or `SHOPMIND_OUTPUT_DIR` to override either path. To regenerate the synthetic CSVs from the source product catalog, run:

```powershell
.\.venv\Scripts\python.exe .\src\generate_synthetic_data.py
```

See [the synthetic dataset guide](docs/synthetic_dataset.md) for dataset details and [the Android handoff](docs/Android_Recommendation_Implementation_Handoff.md) for the integration contract.
