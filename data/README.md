# Data folders

- `synthetic/` holds the demo dataset used by default. Its product catalog is the single catalog source; the generator reads it and recreates the fabricated users and transactions in the same folder. The users and transactions are synthetic and must not be described as actual customer behavior.
- `source/` is reserved for local user, order, and order-item exports. Put CSV exports there if needed; Git ignores CSV files in this folder, and the pipeline does not read them.

See `../docs/synthetic_dataset.md` for the dataset scenarios and regeneration instructions.
