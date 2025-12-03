import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

# Load dataset
df = pd.read_csv('../dataset/jee_data.csv')
print(f"Dataset loaded: {len(df)} rows")
print(df.head())

# Features
feature_names = ['marks', 'physics', 'chemistry', 'maths']
X = df[feature_names]

# Targets
y_percentile = df['percentile']
y_rank = df['rank']

# Splitting data for proper evaluation
X_train, X_test, y_perc_train, y_perc_test, y_rank_train, y_rank_test = train_test_split(
    X, y_percentile, y_rank, test_size=0.2, random_state=42
)

# Using polynomial regression for better curve fitting
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
X_poly_full = poly.fit_transform(X) 

# Training percentile model
model_percentile = LinearRegression()
model_percentile.fit(X_poly_full, y_percentile)

# Training rank model
model_rank = LinearRegression()
model_rank.fit(X_poly_full, y_rank)

# Evaluating on test set
model_perc_eval = LinearRegression().fit(X_train_poly, y_perc_train)
model_rank_eval = LinearRegression().fit(X_train_poly, y_rank_train)

y_perc_pred = model_perc_eval.predict(X_test_poly)
y_rank_pred = model_rank_eval.predict(X_test_poly)

# Saving models
with open('model.pkl', 'wb') as f:
    pickle.dump({
        'model_percentile': model_percentile,
        'model_rank': model_rank,
        'poly': poly,
        'feature_names': feature_names
    }, f)

print("\n" + "="*60)
print("MODELS TRAINED AND SAVED AS model.pkl")
print("="*60)

print("\n" + "-"*60)
print("DATASET STATISTICS")
print("-"*60)
print(f"Total samples: {len(df)}")
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"\nFeature ranges:")
for col in feature_names:
    print(f"  {col:12}: min={df[col].min():6.1f}, max={df[col].max():6.1f}, mean={df[col].mean():6.1f}")
print(f"\nTarget ranges:")
print(f"  percentile : min={df['percentile'].min():6.2f}, max={df['percentile'].max():6.2f}")
print(f"  rank       : min={df['rank'].min():6.0f}, max={df['rank'].max():6.0f}")

print("\n" + "-"*60)
print("PERCENTILE MODEL METRICS")
print("-"*60)
print(f"R² Score (Train): {model_percentile.score(X_poly_full, y_percentile):.4f}")
print(f"R² Score (Test):  {r2_score(y_perc_test, y_perc_pred):.4f}")
print(f"MAE (Test):       {mean_absolute_error(y_perc_test, y_perc_pred):.4f}")
print(f"RMSE (Test):      {np.sqrt(mean_squared_error(y_perc_test, y_perc_pred)):.4f}")

print("\n" + "-"*60)
print("RANK MODEL METRICS")
print("-"*60)
print(f"R² Score (Train): {model_rank.score(X_poly_full, y_rank):.4f}")
print(f"R² Score (Test):  {r2_score(y_rank_test, y_rank_pred):.4f}")
print(f"MAE (Test):       {mean_absolute_error(y_rank_test, y_rank_pred):,.0f}")
print(f"RMSE (Test):      {np.sqrt(mean_squared_error(y_rank_test, y_rank_pred)):,.0f}")

print("\n" + "-"*60)
print("MODEL INFO")
print("-"*60)
print(f"Algorithm: Polynomial Regression (degree=2)")
print(f"Number of features (after polynomial): {X_poly_full.shape[1]}")
print(f"Polynomial features include: original, squared, and interaction terms")

print("\n" + "="*60)
print("TEST PREDICTIONS")
print("="*60)

test_cases = [
    [280, 95, 90, 95],
    [250, 85, 80, 85],
    [200, 70, 65, 65],
    [150, 50, 50, 50],
    [100, 35, 30, 35]
]

for test in test_cases:
    # Creating DataFrame with feature names
    test_df = pd.DataFrame([test], columns=feature_names)
    test_poly = poly.transform(test_df)
    pred_percentile = model_percentile.predict(test_poly)[0]
    pred_rank = model_rank.predict(test_poly)[0]
    pred_percentile = max(0, min(99.99, pred_percentile))
    pred_rank = max(1, int(pred_rank))
    print(f"Marks={test[0]:3d} | Percentile: {pred_percentile:6.2f}% | Rank: {pred_rank:,}")
