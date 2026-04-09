import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib
import matplotlib.pyplot as plt

from preprocess import load_data, preprocess

DATA_PATH = "data/Telco-Customer-Churn.csv"

# Load data
df = load_data(DATA_PATH)

# Preprocess
df = preprocess(df)

print("\nAfter preprocessing:\n", df.dtypes)

# Split
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("\nAccuracy:", accuracy_score(y_test, y_pred))

# Save model
joblib.dump(model, "model/churn_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

# Save feature columns
joblib.dump(X.columns.tolist(), "model/columns.pkl")

# 🔥 Save feature importance
importance = model.coef_[0]
features = X.columns
joblib.dump((features, importance), "model/importance.pkl")