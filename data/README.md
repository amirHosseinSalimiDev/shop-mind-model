# Data folders

- `synthetic/` holds the demo dataset used by default. Its product catalog is the single catalog source; the generator reads it and recreates the fabricated users and transactions in the same folder. The users and transactions are synthetic and must not be described as actual customer behavior.
- `source/` may contain local user, order, and order-item exports retained for reference. They are ignored by Git and are not pipeline inputs.

See `../docs/synthetic_dataset.md` for the dataset scenarios and regeneration instructions.
