import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create models folder if not exists
os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)

# -----------------------------
# STEP 1: CREATE SYNTHETIC DATA
# -----------------------------
np.random.seed(42)

data = pd.DataFrame({
    "area": np.random.randint(500, 5000, 500),
    "bedrooms": np.random.randint(1, 6, 500),
    "bathrooms": np.random.randint(1, 4, 500),
    "age": np.random.randint(0, 30, 500),
    "parking": np.random.randint(0, 3, 500)
})

# Price logic
data["price"] = (
    data["area"] * 3000 +
    data["bedrooms"] * 50000 +
    data["bathrooms"] * 30000 -
    data["age"] * 2000 +
    data["parking"] * 20000 +
    np.random.randint(-50000, 50000, 500)
)

print("Dataset Sample:\n", data.head())

# -----------------------------
# STEP 2: TRAIN TEST SPLIT
# -----------------------------
X = data.drop("price", axis=1)
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# STEP 3: MODEL TRAINING
# -----------------------------
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# STEP 4: EVALUATION
# -----------------------------
pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

print("\nModel Performance:")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2:", r2)

# -----------------------------
# STEP 5: SAVE MODEL
# -----------------------------
joblib.dump(model, "models/house_model.joblib")
print("\n✅ Model saved in models/house_model.joblib")
