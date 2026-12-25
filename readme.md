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
| Decision Tree (max_depth=5) | 0.775 | 0.688 | not measured |
| Random Forest (100 trees) | 0.964 | 0.705 | not measured |

## Key takeaways
1. The simplest model, Linear Regression, scored best (R2 0.713) and cut the typical error from 119.8 to 64.1 lakh compared with the baseline.
2. The Random Forest memorized the training data: train R2 0.96 vs test R2 0.71, a gap of about 26 points.
3. Two traps would have ruined the results: data leakage (`price_per_sqft` is built from the target price) and numbers hiding as text (ranges and units in `total_sqft`, and a fill with the word "median" that turned `bath` and `balcony` into text).

## Limitations
- Outliers were cut with a global percentile rule; cutting per location would be better.
- The tree and forest were not tuned with cross-validation.
- RMSE was not measured for the tree and forest.

## Tech
Python, pandas, NumPy, scikit-learn, Jupyter Notebook.