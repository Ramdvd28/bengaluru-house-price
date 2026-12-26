# Bengaluru House Price Prediction

Predict house prices (in lakhs of rupees) from area, bedrooms, bathrooms, location and more, using regression in Python.

## Data
- 13,320 listings, 9 columns (Bengaluru House Price Data, Kaggle)
- Median test price: about 68 lakh

## Cleaning and preparation
- `total_sqft` held ranges ("2100 - 2850") and units ("34.46Sq. Meter"). Converted ranges to their average and dropped the 46 rows that could not be converted.
- Filled `bath` and `balcony` with the median. Dropped rows missing `size` or `location`, and dropped `society` (about 41% missing).
- Turned `size` ("2 BHK") into a number, `bhk`, and `availability` into `ready_to_move` (1/0).
- Removed impossible rows (under 300 sqft per bedroom), then the cheapest and priciest 1% by price per sqft. 12,261 rows remained.
- Dropped `price_per_sqft` before training, because it is built from the target (data leakage).
- Grouped 960 rare locations (10 or fewer listings) into "other", then one-hot encoded `location` and `area_type`: 230 features.
- 80/20 train/test split (9,808 train rows, 2,453 test rows).

## Baseline
Always predicting the average training price gives RMSE 119.8 lakh and R2 about 0. Every model has to beat this.

## Results
| Model | Train R2 | Test R2 | Test RMSE |
|---|---|---|---|
| Baseline (average price) | - | about 0 | 119.8 |
| Linear Regression | not measured | **0.713** | **64.1** |
| Decision Tree (max_depth=5) | 0.775 | 0.688 | 66.9 |
| Random Forest (100 trees) | 0.964 | 0.705 | 65.1 |
| Random Forest (tuned: max_depth=10, min_samples_leaf=2) | 0.87 | 0.687 | 67 |

Typical miss (MAE, in lakh): Linear 31.8, Tree 31.7, Random Forest 26.6, tuned Random Forest 29.5.

Cross-validation R2 (3 folds, training data): Linear 0.710, tuned Random Forest 0.750.

## Key takeaways
1. The simplest model, Linear Regression, scored best on the test set (R2 0.713) and cut the typical error from 119.8 to 64.1 lakh compared with the baseline.
2. The Random Forest memorized the training data: train R2 0.96 vs test R2 0.71, a gap of about 26 points.
3. Two traps would have ruined the results: data leakage (`price_per_sqft` is built from the target price) and numbers hiding as text (ranges and units in `total_sqft`, and a fill with the word "median" that turned `bath` and `balcony` into text).
4. Tuning the forest made it look better than Linear in cross-validation (0.750 vs 0.710), but not on the test set (0.687 vs 0.713). The two models are within noise of each other, and picking the best settings by CV makes the CV score slightly optimistic.

## Limitations
- Outliers were cut with a global percentile rule; cutting per location would be better.
- The best forest settings (max_depth=10, min_samples_leaf=2) sat at the edge of the tuning grid, so a wider grid might do better.

## Extra experiments

**Log-target model (log price and log sqft).**
RMSE 81.2, MAE 28.7, R² 0.54.
The MAE is better than Linear Regression (31.8), but RMSE and R² are worse.
The model predicts percentage errors well on normal houses. On a few very expensive houses, `exp` turns a 2x error into a huge rupee miss, and RMSE squares it. So Linear Regression stays the best overall model.

**Wider Random Forest grid.**
Grid: `max_depth` [6, 8, 10, 12], `min_samples_leaf` [1, 2, 3].
Best: `max_depth=12`, `min_samples_leaf=1`.
CV R² 0.754, test R² 0.70, RMSE 65.7, MAE 28.9.
Train R² is 0.91, so the forest overfits. More tuning barely changed the test score, so better features matter more than a wider grid.

## Tech
Python, pandas, NumPy, scikit-learn, Jupyter Notebook.