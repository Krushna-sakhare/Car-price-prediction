"""Train Linear Regression and Lasso models for used-car price prediction."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "car_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["selling_price"])
y = df["selling_price"]

categorical = ["brand", "model", "fuel", "transmission"]
numeric = ["year", "km_driven", "owner_count"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])
preprocessing = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric),
    ("categorical", categorical_pipeline, categorical)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

models = {
    "linear_regression": LinearRegression(),
    "lasso_regression": Lasso(alpha=0.1, max_iter=10000)
}

best_name, best_pipeline, best_mae = None, None, float("inf")
for name, estimator in models.items():
    pipeline = Pipeline([
        ("preprocessing", preprocessing),
        ("model", estimator)
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)
    print(f"\\n{name}")
    print(f"MAE:  ₹{mae:,.2f}")
    print(f"RMSE: ₹{rmse:,.2f}")
    print(f"R2:   {r2:.3f}")
    if mae < best_mae:
        best_name, best_pipeline, best_mae = name, pipeline, mae

joblib.dump(best_pipeline, MODEL_DIR / "best_car_price_model.joblib")
print(f"\\nSaved best model: {best_name}")
print("Note: this project uses a small illustrative demo dataset.")
print("Use a larger verified dataset before drawing real-world conclusions.")
