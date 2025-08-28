import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the Iris dataset without needing a local CSV
try:
    # Prefer seaborn's online dataset if available
    df = sns.load_dataset("iris")
    if "species" in df.columns:
        df = df.rename(columns={"species": "Species"})
except Exception:
    # Fallback to scikit-learn's built-in dataset (no internet required)
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["Species"] = df["target"].apply(lambda idx: iris.target_names[idx])
    df = df.drop(columns=["target"])

X = df.drop(columns=["Species"])
y = df["Species"]

encoder = LabelEncoder()
y = encoder.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=encoder.classes_))

importances = clf.feature_importances_
plt.figure(figsize=(6,4))
sns.barplot(x=importances, y=X.columns, palette="viridis")
plt.title("Feature Importance in Iris Classification")
plt.show()

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=encoder.classes_, yticklabels=encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
