# ShopMind On-Device Recommendation System
## AI Agent Implementation Context and Next Steps

You are working on the ShopMind Android application, an e-commerce university project built with Kotlin, Jetpack Compose, Room, and on-device LiteRT/TFLite inference.

The recommendation system has already been trained and validated on the Python side. Your job from this point forward is to integrate the existing recommendation pipeline into the Android application without changing the model contract or preprocessing behavior.

Do not retrain the model unless explicitly requested.


# 1. Project Goal

Implement an on-device product recommendation system for ShopMind.

The recommendation system must use purchase history as its personalization signal.

Do NOT use:

- Views
- Clicks
- Search history
- Favorites
- UserBehavior
- Product impressions
- Browsing history
- Other behavioral signals

The only personalization signal is the user's completed purchase history.

The recommendation system must run entirely on the Android device.

There is no recommendation backend.


# 2. Current Recommendation Architecture

The current architecture is:

Room Purchase History
        ↓
Purchased Product IDs
        ↓
Product Entities
        ↓
Product Feature Encoder
        ↓
229-dimensional Product Vector
        ↓
Weighted User Profile Builder
        ↓
229-dimensional User Profile
        ↓
Candidate Product Filtering
        ↓
Candidate Product Feature Vector
        ↓
Concatenate User Profile + Candidate Product
        ↓
458-dimensional Float32 input
        ↓
LiteRT Model
        ↓
Relevance Score
        ↓
Sort Descending
        ↓
Top-K Recommendations


# 3. Existing Model Artifacts

The trained model already exists.

Model:

recommendation_model.tflite

Metadata:

feature_metadata.json

Both files were generated from the same Python recommendation pipeline and must be treated as the source of truth for Android integration.

The Android implementation must reproduce the preprocessing contract defined by these files.


# 4. Dataset Used for Training and Evaluation

The current synthetic dataset contains:

Products: 194
Users: 250
Raw Orders: 1371
Completed Orders: 1158
Raw Order Items: 3579
Valid Completed Interactions: 3048
Unique Users with Purchases: 230
Unique Purchased Products: 194
Eligible Users: 225

The dataset directory is:

C:\Users\AmirHossein\Desktop\model-test-data\synthetic-shopmind


# 5. Product Feature Contract

Every product is converted into exactly 229 features.

Feature composition:

24 Category Features
+
64 Brand Features
+
138 Tag Features
+
3 Numeric Features
=
229 Features


The exact feature order is stored in:

feature_metadata.json

Do NOT manually create a different feature order in Kotlin.

Do NOT assume alphabetical order unless it exactly matches feature_metadata.json.

Android must use the feature_names array from feature_metadata.json as the source of truth.


# 6. Category Features

Category is One-Hot encoded.

Examples include:

category_beauty
category_fragrances
category_furniture
category_groceries
category_home-decoration
category_kitchen-accessories
category_laptops
category_mens-shirts
category_mens-shoes
category_mens-watches
category_mobile-accessories
category_motorcycle
category_skin-care
category_smartphones
category_sports-accessories
category_sunglasses
category_tablets
category_tops
category_vehicle
category_womens-bags
category_womens-dresses
category_womens-jewellery
category_womens-shoes
category_womens-watches


# 7. Brand Features

Brand is One-Hot encoded.

The metadata contains the exact brand vocabulary.

Unknown brands are represented using:

brand_UNKNOWN

For example:

Apple
→ brand_apple = 1

Unknown
→ brand_UNKNOWN = 1


# 8. Tag Features

Tags use Multi-Hot encoding.

A product may contain multiple tags.

For example:

["electronics", "wireless earphones"]

must result in:

tag_electronics = 1
tag_wireless earphones = 1

All other tag features remain 0.

The exact tag vocabulary and order are defined by feature_metadata.json.


# 9. Numeric Features

The last three product features are:

price
rating
discount

Their exact indices are:

price    = index 226
rating   = index 227
discount = index 228


## Price preprocessing

Price uses:

log1p(max(price, 0))

Then Min-Max normalization.

Training metadata:

min = 0.5822156071662903
max = 10.518699645996094

Formula:

normalizedPrice =
    (log1p(max(price, 0)) - 0.5822156071662903)
    /
    (10.518699645996094 - 0.5822156071662903)


## Rating preprocessing

Rating uses identity transformation followed by Min-Max normalization.

min = 2.509999990463257
max = 4.989999771118164

Formula:

normalizedRating =
    (rating - 2.509999990463257)
    /
    (4.989999771118164 - 2.509999990463257)


## Discount preprocessing

Discount uses identity transformation followed by Min-Max normalization.

min = 0.03999999910593033
max = 19.610000610351562

Formula:

normalizedDiscount =
    (discount - 0.03999999910593033)
    /
    (19.610000610351562 - 0.03999999910593033)


# 10. User Profile Construction

The model does not receive a raw user ID or raw purchase records.

A User Profile must first be constructed from completed purchase history.

The process is:

User ID
    ↓
Completed Orders
    ↓
Order Items
    ↓
Purchased Products
    ↓
Product Feature Vectors
    ↓
Weighted Aggregation
    ↓
L2 Normalization
    ↓
229-dimensional User Profile


Purchase quantity is used as a weight.

Weight:

log1p(quantity)

For each user's purchased products, calculate a weighted average of their 229-dimensional product vectors.

Then apply L2 normalization exactly as done by the Python pipeline.


# 11. Model Input Contract

The model input dimension is:

458

It is constructed as:

User Profile [229]
+
Candidate Product Features [229]
=
Model Input [458]


The exact contract is:

concatenate(user_profile, candidate_product_features)


Therefore:

indices 0..228:
User Profile

indices 229..457:
Candidate Product Features


Do not reverse this order.

Do not pass the product vector first.

Do not pass only the user profile.

Do not pass a user ID directly to the model.


# 12. LiteRT Model Contract

Model:

recommendation_model.tflite

Input:

shape = [1, 458]
dtype = float32

Output:

shape = [1, 1]
dtype = float32

The model is not quantized.

Therefore Android should provide a FloatArray containing 458 float32-compatible values.


# 13. Meaning of Model Output

The model output is:

candidate relevance score

It is NOT a purchase probability.

For example:

Product A → 0.82
Product B → 0.64
Product C → 0.31

means the model ranks Product A as more relevant than Product B and Product C.

Do not interpret:

0.82

as:

82% probability of purchase.


# 14. Candidate Product Filtering

Before running LiteRT inference, filter candidates.

Current candidate rules:

1. Product must be in stock.
2. Product must not already have been purchased by the current user.

Conceptually:

candidate =
    product.stock > 0
    AND
    product.id NOT IN purchasedProductIds


# 15. New User Handling

If the user has no completed purchases, a personalized User Profile cannot be constructed.

Do NOT run personalized LiteRT inference for such users.

Use a non-personalized fallback instead.

Possible fallback:

- Popular products
- High-rated products
- Available products

The fallback must be clearly separated from personalized recommendations.


# 16. Existing User Recommendation Flow

For a user with purchase history:

1. Get the current user ID.
2. Query completed purchases from Room.
3. Resolve purchased Product entities.
4. Encode every purchased product into a 229-dimensional vector.
5. Build the weighted User Profile.
6. L2-normalize the User Profile.
7. Load candidate products.
8. Remove already purchased products.
9. Remove out-of-stock products.
10. Encode every candidate product into a 229-dimensional vector.
11. Concatenate User Profile + Candidate Product Vector.
12. Run LiteRT inference.
13. Read the relevance score.
14. Sort candidates by descending score.
15. Return Top-K products.


# 17. Android Architecture

Do not put ML logic directly inside the Compose UI or ViewModel.

Use a dedicated recommendation layer.

Recommended structure:

recommendation/
    data/
    domain/
    ml/


Suggested components:

RecommendationRepository
RecommendationEngine
LiteRTRecommendationEngine
ProductFeatureEncoder
UserProfileBuilder
RecommendationCandidateProvider


Recommended flow:

HomeScreen
    ↓
HomeViewModel
    ↓
RecommendationRepository
    ↓
RecommendationEngine
    ├── PurchaseHistoryProvider
    ├── ProductFeatureEncoder
    ├── UserProfileBuilder
    └── LiteRTRecommendationEngine
            ↓
           LiteRT
    ↓
List<RecommendedProduct>
    ↓
HomeViewModel
    ↓
Compose UI


The UI must not know about:

- TFLite/LiteRT tensors
- Feature vectors
- Feature indices
- Normalization values
- Model input dimensions
- User profile construction


# 18. Android Assets

Place the existing model artifacts in:

app/src/main/assets/

Required files:

recommendation_model.tflite
feature_metadata.json


The Android implementation must load these files from assets.


# 19. FeatureMetadata Component

Implement a Kotlin component responsible for loading:

feature_metadata.json

It should expose at minimum:

- featureDimension
- featureNames
- modelInputDimension
- numericPreprocessing
- modelInputContract

The metadata must be parsed from the actual JSON file rather than duplicated manually throughout the codebase.


# 20. ProductFeatureEncoder

Implement:

ProductFeatureEncoder

Responsibility:

ProductEntity
    ↓
FloatArray(229)


It must:

1. Initialize a 229-element FloatArray with zeros.
2. Find the feature index for the product category.
3. Set the corresponding category feature to 1.
4. Find the feature index for the brand.
5. Set the corresponding brand feature to 1.
6. Parse product tags.
7. Set the corresponding tag features to 1.
8. Calculate normalized price.
9. Calculate normalized rating.
10. Calculate normalized discount.
11. Return the final FloatArray.


The encoder must use feature_metadata.json for feature indices.


# 21. UserProfileBuilder

Implement:

UserProfileBuilder

Responsibility:

List<PurchasedProduct>
    ↓
List<ProductVector>
    ↓
Weighted Average
    ↓
L2 Normalization
    ↓
FloatArray(229)


For each purchased product:

weight = log1p(quantity)

Then:

weightedProfile =
    sum(productVector * weight)
    /
    sum(weights)

Finally apply L2 normalization.


# 22. LiteRTRecommendationEngine

Implement:

LiteRTRecommendationEngine

Responsibilities:

1. Load recommendation_model.tflite.
2. Initialize LiteRT Interpreter.
3. Allocate tensors.
4. Validate model input dimension.
5. Accept User Profile and Product Vector.
6. Build a 458-element FloatArray.
7. Run inference.
8. Return the relevance score.


Conceptually:

val input = FloatArray(458)

userProfile.copyInto(
    destination = input,
    destinationOffset = 0
)

productVector.copyInto(
    destination = input,
    destinationOffset = 229
)

interpreter.run(input.reshape(1, 458), output)

return output[0][0]


Use the actual LiteRT Android API appropriate for the project's configured dependencies.


# 23. RecommendationRepository

RecommendationRepository should coordinate the complete flow.

Example conceptual API:

getRecommendations(
    userId: Long,
    limit: Int
): List<RecommendedProduct>


Behavior:

If user has no purchases:

return fallback recommendations.

Otherwise:

load purchases
→ build profile
→ load candidates
→ encode candidates
→ run model
→ sort scores
→ return Top-K.


# 24. Room Integration

Use the existing ShopMind Room database.

The recommendation system should retrieve:

- Users
- Orders
- Order Items
- Products


The important relationship is:

User
→ Orders
→ Order Items
→ Product IDs
→ Products


Only completed orders should contribute to the User Profile.


# 25. Important Consistency Requirement

Python and Android must produce identical feature vectors for identical input data.

The following must remain identical:

- Category vocabulary
- Brand vocabulary
- Tag vocabulary
- Feature order
- Unknown brand handling
- Price transformation
- Price normalization
- Rating normalization
- Discount normalization
- Quantity weighting
- User profile aggregation
- L2 normalization
- User/Product concatenation order


The most important validation rule is:

Python Product Vector == Android Product Vector

and:

Python User Profile == Android User Profile


# 26. Testing Strategy

Before connecting the recommendation system to the Compose UI, create unit/integration tests.


## Test 1 - Product Feature Encoding

Use a known product from the synthetic dataset.

Generate its 229-dimensional vector in Python.

Generate the same vector in Kotlin.

Compare all 229 values.

They should be equal within a small floating-point tolerance.


## Test 2 - Numeric Preprocessing

Verify Android produces the same values as Python for:

- price
- rating
- discount


## Test 3 - User Profile

Use a known synthetic user, such as:

10026

Use exactly the same purchase history in Python and Android.

Compare the resulting 229-dimensional User Profile.


## Test 4 - Model Input

Verify:

User Profile = 229
Candidate Product = 229
Combined Input = 458


## Test 5 - LiteRT Score

Run the exact same User + Product pair in Python and Android.

Compare the scores.

Small floating-point differences are acceptable.

The scores should be very close.


# 27. Existing Python Reference Test

A Python script already exists that performs an end-to-end LiteRT recommendation test.

It:

- Loads the synthetic dataset.
- Cleans the data.
- Builds product features.
- Builds purchase history.
- Builds user profiles.
- Selects candidates.
- Creates 458-dimensional inputs.
- Runs LiteRT.
- Sorts candidates.
- Prints Top-K recommendations.
- Compares the Neural model with the Content-Based baseline.

The reference user used during testing:

10026


Example LiteRT results:

1. Product 134 - Vivo S1
   Score: 0.796408

2. Product 136 - Vivo X21
   Score: 0.795337

3. Product 126 - Oppo F19 Pro Plus
   Score: 0.793527

4. Product 127 - Oppo K1
   Score: 0.784745

5. Product 124 - iPhone X
   Score: 0.773072


This proves that the current recommendation_model.tflite can successfully perform inference using a generated User Profile and Candidate Product Vector.


# 28. Current Evaluation Results

The current synthetic evaluation contains:

Test users with evaluable profiles: 34
Evaluation folds: 305

Content-Based:

Hit Rate @5:
0.42295

NDCG @5:
0.35985

Hit Rate @10:
0.47869

NDCG @10:
0.37763

MRR:
0.35683

Median Rank:
14


Neural:

Hit Rate @5:
0.35410

NDCG @5:
0.25490

Hit Rate @10:
0.42295

NDCG @10:
0.27724

MRR:
0.24290

Median Rank:
23


Popularity:

Hit Rate @5:
0.03279

NDCG @5:
0.01775

Hit Rate @10:
0.06230

NDCG @10:
0.02708

MRR:
0.03265

Median Rank:
80


These are synthetic-data evaluation results only.

The current Content-Based baseline performs better than the Neural model on this evaluation.

Do not assume that the Neural model is automatically better simply because it uses a neural network.

Do not change the current model architecture unless explicitly requested.


# 29. Implementation Order

Implement the Android integration in the following order.

Step 1:
Copy:

recommendation_model.tflite

into Android assets.

Step 2:
Copy:

feature_metadata.json

into Android assets.

Step 3:
Implement FeatureMetadata parser.

Step 4:
Implement ProductFeatureEncoder.

Step 5:
Write ProductFeatureEncoder tests.

Step 6:
Implement UserProfileBuilder.

Step 7:
Write UserProfileBuilder tests.

Step 8:
Implement LiteRTRecommendationEngine.

Step 9:
Run the same User/Product inference in Python and Android.

Step 10:
Compare model scores.

Step 11:
Implement candidate filtering.

Step 12:
Connect the recommendation engine to Room.

Step 13:
Implement RecommendationRepository.

Step 14:
Connect RecommendationRepository to HomeViewModel.

Step 15:
Display Top-K recommendations in Compose.

Step 16:
Implement the new-user fallback.

Step 17:
Run the application on a physical Android device.

Step 18:
Measure inference latency and memory usage.


# 30. Current Project Status

Completed:

[x] Synthetic dataset
[x] Product preprocessing
[x] Purchase history generation
[x] Completed-order filtering
[x] Product feature engineering
[x] 229-dimensional product vectors
[x] User profile generation
[x] Quantity-weighted profiles
[x] User-level train/validation/test split
[x] Training pair generation
[x] Neural model training
[x] Model evaluation
[x] Content-Based baseline
[x] Popularity baseline
[x] Ranking metrics
[x] Feature metadata generation
[x] LiteRT/TFLite model export
[x] LiteRT model inspection
[x] LiteRT inference test
[x] End-to-end Python recommendation test
[x] User 10026 recommendation test


Remaining:

[ ] Android FeatureMetadata parser
[ ] Android ProductFeatureEncoder
[ ] Android UserProfileBuilder
[ ] Android LiteRTRecommendationEngine
[ ] Candidate filtering
[ ] Room integration
[ ] RecommendationRepository
[ ] ViewModel integration
[ ] Compose UI integration
[ ] New-user fallback
[ ] Python-vs-Android vector comparison
[ ] Python-vs-Android inference comparison
[ ] Physical device testing
[ ] Performance measurement


# 31. Critical Rules for the AI Agent

When implementing the Android integration:

1. Do not retrain the model.
2. Do not change the 229-feature contract.
3. Do not change the 458-input contract.
4. Do not reorder feature_names.
5. Do not manually invent normalization values.
6. Use feature_metadata.json as the source of truth.
7. Do not add views, clicks, favorites, searches, or UserBehavior as recommendation signals.
8. Use only completed purchase history for personalization.
9. Do not pass raw purchase data directly to LiteRT.
10. Always construct the 229-dimensional User Profile first.
11. Always concatenate User Profile first and Product Vector second.
12. Do not interpret the model output as purchase probability.
13. Exclude already purchased products from candidates.
14. Exclude out-of-stock products.
15. Do not put recommendation/ML logic inside Compose UI.
16. Keep the Python implementation as the reference implementation.
17. Validate Android output against the Python reference before considering the integration complete.


# 32. Final Target Architecture

The final system should behave as follows:

Existing User:

User ID
    ↓
Room
    ↓
Completed Purchase History
    ↓
Purchased Products
    ↓
ProductFeatureEncoder
    ↓
Product Vectors [229]
    ↓
UserProfileBuilder
    ↓
User Profile [229]
    ↓
Candidate Products
    ↓
ProductFeatureEncoder
    ↓
Candidate Vector [229]
    ↓
Concatenate
    ↓
[458]
    ↓
LiteRT
    ↓
Relevance Score
    ↓
Sort Descending
    ↓
Top-K
    ↓
Compose UI


New User:

User ID
    ↓
No Completed Purchases
    ↓
No Personalized User Profile
    ↓
Fallback Recommendation
    ↓
Compose UI


# 33. Definition of Done

The implementation is considered complete when:

1. recommendation_model.tflite is loaded successfully on Android.
2. feature_metadata.json is loaded successfully.
3. Android generates the same 229-dimensional Product Vector as Python.
4. Android generates the same 229-dimensional User Profile as Python.
5. Android constructs the same 458-dimensional model input.
6. Android LiteRT inference produces a score close to Python inference.
7. Room purchase history is used as the personalization source.
8. Purchased and out-of-stock products are excluded from candidates.
9. Top-K recommendations are returned to the application layer.
10. New users receive a non-personalized fallback.
11. Recommendation logic is isolated from Compose UI.
12. The system works successfully on a physical Android device.
13. No server-side recommendation service is required.


# 34. Final Reference Flow

The complete intended implementation is:

Room
    ↓
Purchase History
    ↓
ProductFeatureEncoder
    ↓
Product Vector [229]
    ↓
UserProfileBuilder
    ↓
User Profile [229]
    ↓
Candidate Product
    ↓
ProductFeatureEncoder
    ↓
Candidate Vector [229]
    ↓
User [229] + Product [229]
    ↓
Model Input [458]
    ↓
recommendation_model.tflite
    ↓
Relevance Score
    ↓
Ranking
    ↓
Top-K Products
    ↓
RecommendationRepository
    ↓
ViewModel
    ↓
Jetpack Compose UI

The Python pipeline is the reference implementation. The Android implementation must reproduce its preprocessing and inference behavior rather than creating a new recommendation algorithm.