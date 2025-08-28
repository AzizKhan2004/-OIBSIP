import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("C:/Users/91939/Desktop/car data.csv")

df = df.drop("Car_Name", axis=1)

le = LabelEncoder()
for col in ["Fuel_Type", "Selling_type", "Transmission"]:
    df[col] = le.fit_transform(df[col])

X = df.drop("Selling_Price", axis=1)
y = df["Selling_Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(random_state=42, n_estimators=200)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("R² Score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

feature_importances = pd.Series(model.feature_importances_, index=X.columns)
print("\nFeature Importances:\n", feature_importances.sort_values(ascending=False))
