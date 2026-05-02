import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------
# STEP 1: CREATE DATA
# ---------------------------
np.random.seed(42)

data = pd.DataFrame({
    "area": np.random.randint(500, 4000, 200),
    "bedrooms": np.random.randint(1, 5, 200),
    "bathrooms": np.random.randint(1, 4, 200),
    "age": np.random.randint(0, 30, 200),
    "location_score": np.random.randint(1, 10, 200)
})

data["price"] = (
    data["area"] * 3000 +
    data["bedrooms"] * 50000 +
    data["bathrooms"] * 30000 -
    data["age"] * 10000 +
    data["location_score"] * 80000 +
    np.random.randint(-50000, 50000, 200)
)

print("Dataset Preview:")
print(data.head())

# ---------------------------
# STEP 2: EDA
# ---------------------------
sns.pairplot(data)
plt.savefig("outputs/pairplot.png")

# ---------------------------
# STEP 3: SPLIT
# ---------------------------
X = data.drop("price", axis=1)
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ---------------------------
# STEP 4: MODELS
# ---------------------------
lr = LinearRegression()
rf = RandomForestRegressor()

lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# ---------------------------
# STEP 5: PREDICTION
# ---------------------------
lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)

# ---------------------------
# STEP 6: EVALUATION
# ---------------------------
def evaluate(y_true, y_pred, name):
    print(f"\n{name}")
    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("R2:", r2_score(y_true, y_pred))

evaluate(y_test, lr_pred, "Linear Regression")
evaluate(y_test, rf_pred, "Random Forest")

# ---------------------------
# STEP 7: GRAPH
# ---------------------------
plt.figure()
plt.scatter(y_test, rf_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.savefig("outputs/prediction.png")

# ---------------------------
# STEP 8: SAMPLE INPUT
# ---------------------------
sample = [[2000, 3, 2, 5, 8]]
pred = rf.predict(sample)

print("\nPredicted Price:", pred[0])