import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load data
df = fetch_california_housing(as_frame=True).frame

# 2. Explore data
print(df.head())
df.info()
print(df.describe())
print(df.isnull().sum())

# 3. Split into input (X) and answer (y)
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]

# 4. Keep 20% of data for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 5. Train and compare two models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)      # learn
    pred = model.predict(X_test)     # predict
    print(name)
    print("  MAE:", mean_absolute_error(y_test, pred))
    print("  R2 :", r2_score(y_test, pred))

    # 6. Graph for Random Forest (the last model)
plt.scatter(y_test, pred, alpha=0.3)
plt.xlabel("Actual price")
plt.ylabel("Predicted price")
plt.title("Actual vs Predicted")
plt.savefig("result.png")
plt.show()