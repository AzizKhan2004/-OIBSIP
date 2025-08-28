import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import os
import numpy as np

# Load Advertising dataset without needing a local CSV
try:
    import statsmodels.api as sm
    rd = sm.datasets.get_rdataset("Advertising", package="ISLR")
    df = rd.data
except Exception:
    # Fallback: generate a synthetic dataset with similar structure
    rng = np.random.default_rng(42)
    num_rows = 200
    tv_spend = rng.uniform(0, 300, size=num_rows)
    radio_spend = rng.uniform(0, 50, size=num_rows)
    newspaper_spend = rng.uniform(0, 120, size=num_rows)
    # True relationship + noise
    sales = 3.0 + 0.045 * tv_spend + 0.18 * radio_spend + 0.01 * newspaper_spend + rng.normal(0, 1.0, size=num_rows)
    df = pd.DataFrame({
        "TV": tv_spend,
        "Radio": radio_spend,
        "Newspaper": newspaper_spend,
        "Sales": sales
    })

print(df.head())
print(df.info())
print(df.describe())

output_dir = os.path.dirname(__file__) if '__file__' in globals() else os.getcwd()
pairplot = sns.pairplot(df, x_vars=["TV", "Radio", "Newspaper"], y_vars="Sales", height=4, aspect=1, kind="scatter")
pairplot_path = os.path.join(output_dir, "sales_pairplot.png")
pairplot.savefig(pairplot_path)
plt.close('all')

X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

coeff_df = pd.DataFrame(model.coef_, X.columns, columns=["Coefficient"])
print(coeff_df)

plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred, alpha=0.7)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
scatter_path = os.path.join(output_dir, "actual_vs_predicted.png")
plt.tight_layout()
plt.savefig(scatter_path)
plt.close()

print(f"Saved pairplot to: {pairplot_path}")
print(f"Saved scatter plot to: {scatter_path}")
