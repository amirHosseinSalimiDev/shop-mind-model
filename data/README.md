# Data folders

- `source/` holds the source product catalog used to regenerate the synthetic dataset. Local user, order, and order-item exports are retained on this machine for reference, ignored by Git, and are not pipeline inputs.
- `synthetic/` holds the fabricated demo dataset used by default. The users and transactions are synthetic and must not be described as actual customer behavior.

See `../docs/synthetic_dataset.md` for the dataset scenarios and regeneration instructions.
