"""
Project 1 — Linear Regression (Session 11 assignment, project 1 of 3)
Predict house prices with linear regression, the way Sessions 07-09 taught it:
features in, target out; 80/20 split; evaluate with MAE / RMSE / R-squared.
Dataset: California housing (built into scikit-learn, no download needed).
Run:  python regression.py
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load data — features X, target y (median house value)
data = fetch_california_housing(as_frame=True)
X, y = data.data, data.target
print(f"Dataset: {X.shape[0]} houses, {X.shape[1]} features: {list(X.columns)}")

# 2. Preprocessing: check for missing values (there are none here — in your
#    food-delivery project you would fill or drop them first, as in Session 08)
print("Missing values per column:\n", X.isnull().sum().to_string())

# 3. Split 80/20 with random_state so the split is reproducible (Session 08)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 4. Train
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate — compare actual vs predicted (Session 09)
y_pred = model.predict(X_test)
print(f"\nMAE  : {mean_absolute_error(y_test, y_pred):.4f}")
print(f"RMSE : {mean_squared_error(y_test, y_pred) ** 0.5:.4f}")
print(f"R^2  : {r2_score(y_test, y_pred):.4f}")

# 6. Save the trained model so an app can load it later (Session 09: .joblib)
joblib.dump(model, "house_price_model.joblib")
print("\nSaved: house_price_model.joblib")

# 7. Sanity check — what does the model say for the first test house?
print(f"First test house — actual: ${y_test.iloc[0] * 100_000:,.0f}, "
      f"predicted: ${y_pred[0] * 100_000:,.0f}")
