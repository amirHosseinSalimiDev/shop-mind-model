# ShopMind recommendation demo — synthetic data

**Prepared:** 2026-09-30  
**Dataset:** `model-test-data/synthetic-shopmind`  
**Recommendation method shown:** content-based cosine similarity over product metadata and a purchase-derived user profile.

> All accounts and purchases below are fabricated for a university presentation. These examples demonstrate how the pipeline behaves on the synthetic data; they are not evidence of real customer preference or production performance.

## How the demo works

1. Keep only completed orders and use their product lines to form a user's profile. Quantity is used as a weight.
2. Represent each product with 229 features: category, brand, tags, and normalized price, rating, and discount.
3. Compare that profile with available products the user has not already purchased. Sort by cosine similarity.

The score is a **similarity score**, not a probability that the user will buy the product. The explanations below call out shared categories, brands, and tags. Numeric features also contribute to the score.

## Example 1 — focused smartphone interest (user 10026)

The completed-purchase history includes several smartphones, including Samsung Galaxy S8, Realme XT, Realme X, and Vivo V9, along with a few products in other categories.

| Rank | Recommendation | Score | Observable match in purchase history |
|---:|---|---:|---|
| 1 | Realme C35 | 0.774 | Smartphone category; `realme` and `smartphones` tags; Realme brand already purchased |
| 2 | Oppo K1 | 0.767 | Smartphone category and `smartphones` tag; Oppo brand already purchased |
| 3 | Samsung Galaxy S7 | 0.744 | Smartphone category; Samsung brand already purchased |
| 4 | Vivo X21 | 0.739 | Smartphone category; Vivo brand already purchased |
| 5 | Oppo F19 Pro Plus | 0.734 | Smartphone category and `smartphones` tag; Oppo brand already purchased |

This is the clearest example of the intended content-based behavior: products in a category the user bought rank above unrelated catalog items.

## Example 2 — more than one interest (user 10027)

This user bought a Samsung tablet, Apple AirPods Max, and several sunglasses, among other items. The top results reflect more than one of those interests.

| Rank | Recommendation | Score | Observable match in purchase history |
|---:|---|---:|---|
| 1 | Samsung Galaxy Tab White | 0.761 | Tablet category and Samsung brand match a purchased Samsung Galaxy Tab |
| 2 | Apple HomePod Mini Cosmic Grey | 0.619 | Apple brand and electronics tags match the purchased Apple headphones |
| 3 | iPad Mini 2021 Starlight | 0.617 | Tablet/electronics features overlap with the tablet and electronics purchases |
| 4 | Green and Black Glasses | 0.603 | Sunglasses/eyewear tags match the sunglasses purchases |
| 5 | Apple Airpods | 0.593 | Apple brand and electronics features match the purchased headphones |

The profile averages signals from multiple purchases, so several interests can appear together in the ranking.

## Example 3 — a visible limitation (user 10032)

This user bought five products in `mens-shoes`, including Nike and Puma shoes. The top recommendations include women's shoes:

| Rank | Recommendation | Score | Why it ranked |
|---:|---|---:|---|
| 1 | Calvin Klein Heel Shoes (`womens-shoes`) | 0.466 | Shares the broad `footwear` tag |
| 2 | Pampi Shoes (`womens-shoes`) | 0.466 | Shares `footwear` and `casual shoes` tags |
| 3 | Golden Shoes Woman (`womens-shoes`) | 0.389 | Shares the broad `footwear` tag |

This demonstrates a limitation in the current features: the general footwear tag can outweigh the difference between men's and women's shoe categories. The model does not understand style or intent beyond the encoded product fields.

## Cold-start example — no completed purchases (user 10001)

This user has no purchase profile, so the system uses completed-purchase popularity as a non-personalized fallback. The first five are Red Shoes, Samsung Galaxy Tab S8 Plus Grey, Black & Brown Slipper, Table Lamp, and Samsung Galaxy Tab White. The fallback scores are normalized popularity values, not personalized similarity scores.

## Offline evaluation on the synthetic data

Eligible users were split by user ID into disjoint training, validation, and test groups (157 / 34 / 34 users, using seed 42). For each test user, one distinct purchased product was hidden in turn. The profile was rebuilt without that product, and the ranker was checked to see where it placed the hidden product. Users without at least two known, distinct completed purchases could not be evaluated this way. Hidden products with no stock were omitted from ranking metrics. The neural model's training pairs also remove the positive target from its profile; validation and test users are separate from training users.

| Method | Hit Rate@5 | Hit Rate@10 | NDCG@10 | MRR | Median target rank |
|---|---:|---:|---:|---:|---:|
| Content similarity | 42.3% (129/305) | 47.9% (146/305) | 0.378 | 0.357 | 14 |
| Neural classifier | 35.4% (108/305) | 42.3% (129/305) | 0.277 | 0.243 | 23 |
| Purchase popularity | 3.3% (10/305) | 6.2% (19/305) | 0.027 | 0.033 | 80 |

The test covered 34 unseen users and 305 available holdout cases; 2 out-of-stock targets were excluded. Across all splits, 225 users had at least two known completed products. The pipeline ignores one deliberate completed-order fixture that refers to a missing product ID.

The compact neural model (15,233 parameters) stopped after 16 epochs and restored the weights from epoch 8. Its validation AUC was 0.687 and validation accuracy was 0.727 on sampled positive/negative pairs. On the more relevant held-out ranking test, it ranked below the content baseline. The content ranker recovers the deliberately generated category/brand patterns better than popularity and this neural classifier on this dataset. Because those patterns were part of data generation, this is a pipeline demonstration—not an estimate of performance on real shoppers. Re-running with the fixed seed and deterministic TensorFlow operations reproduced these metrics.

## Suggested presentation narration

> “ShopMind builds a profile from completed purchases, represents products by category, brand, tags, and a few numeric attributes, then ranks in-stock products the user has not bought. On 305 holdout cases from 34 unseen synthetic users, the content baseline placed a hidden purchased product in its top five about 42% of the time. The neural classifier reached about 35%, while popularity reached about 3%. Users with no completed purchases receive a non-personalized popularity fallback. The examples also expose a limitation: shared tags can produce a category mismatch, such as recommending women's shoes to someone who bought men's shoes. These results explain the prototype; they do not measure real customer behavior.”

## Model status

The displayed personalized recommendation examples come from the **content-based baseline**. User 10001 demonstrates the non-personalized popularity fallback for a user without a purchase profile. The corrected Keras model was trained and evaluated separately. It is retained as an experiment for comparison, but the content baseline is the stronger ranker on this synthetic test and should remain the recommendation method shown as preferred.

## LiteRT conversion check

The experimental neural model was converted to a float32 LiteRT `.tflite` file. Keras and LiteRT scores were compared on all 55,164 candidate inputs from the same 305 user-disjoint test folds.

- Input/output: `[batch, 458]` → `[batch, 1]`, both `float32`
- Maximum absolute score difference: `1.79e-7` (tolerance: `1e-5`)
- Top-1 ranking identical: 305/305 folds
- Exact ordered top-5 identical: 305/305 folds
- LiteRT model size: 63,024 bytes

This confirms conversion parity for the experimental model. It does not change the model comparison above: the content-based ranker still performed better on the held-out synthetic test. The converted file is useful to demonstrate on-device inference, but it is not evidence that the neural model should replace the baseline.
