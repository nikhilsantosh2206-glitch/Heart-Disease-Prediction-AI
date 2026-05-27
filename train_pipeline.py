import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("heart_disease_uci.csv")

# ---------------------------
# STEP 1: DEFINE X and y FIRST
# ---------------------------
X = df.drop(["num", "id", "dataset"], axis=1)
y = df["num"]

# ---------------------------
# STEP 2: COLUMN TYPES
# ---------------------------
num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns

# ---------------------------
# STEP 3: PREPROCESSING
# ---------------------------
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols)
    ]
)

# ---------------------------
# STEP 4: MODEL
# ---------------------------
model = RandomForestClassifier()

clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# ---------------------------
# STEP 5: TRAIN
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

# ---------------------------
# STEP 6: SAVE MODEL
# ---------------------------
joblib.dump(clf, "heart_pipeline.pkl")

print("Model saved successfully!")