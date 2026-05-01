import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("images", exist_ok=True)

np.random.seed(42)

data = pd.DataFrame({
    "area": np.random.randint(500, 5000, 500),
    "bedrooms": np.random.randint(1, 6, 500),
    "bathrooms": np.random.randint(1, 4, 500),
    "age": np.random.randint(0, 30, 500),
    "parking": np.random.randint(0, 3, 500)
})

data["price"] = (
    data["area"] * 3000 +
    data["bedrooms"] * 50000 +
    data["bathrooms"] * 30000 -
    data["age"] * 2000 +
    data["parking"] * 20000
)

# -----------------------------
# EDA VISUALS
# -----------------------------

# Price Distribution
sns.histplot(data["price"], kde=True)
plt.title("Price Distribution")
plt.savefig("images/price_distribution.png")
plt.close()

# Correlation Heatmap
sns.heatmap(data.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("images/correlation.png")
plt.close()

print("✅ Graphs saved in images/")
