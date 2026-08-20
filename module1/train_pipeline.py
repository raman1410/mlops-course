import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Load data
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

# 2. Split 80/20, stratified to preserve label ratio, seeded for reproducibility
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,random_state=42,stratify=y
)

# 3. Preprocessing + model as ONE unit
pipeline = Pipeline([
    ("scaler", StandardScaler()),                     # learns mean/std from train data only
    ("model", RandomForestClassifier(n_estimators=500,random_state=42)),
])

# 4. Train (scaler fits, then model trains on scaled data)
pipeline.fit(X_train, y_train)

train_acc = pipeline.score(X_train, y_train)
test_acc = pipeline.score(X_test, y_test)
print(f"train acc: {train_acc:.3f}   test acc: {test_acc:.3f}   gap: {train_acc - test_acc:.3f}")

# 5. Evaluate on held-out test data
preds = pipeline.predict(X_test)
print(f"accuracy:  {accuracy_score(y_test, preds):.3f}")
print(f"precision: {precision_score(y_test, preds):.3f}")
print(f"recall:    {recall_score(y_test, preds):.3f}")
print(f"f1:        {f1_score(y_test, preds):.3f}")

# 6. Serialize the single artifact: preprocessing + model together
joblib.dump(pipeline, "pipeline.joblib")
print("saved pipeline.joblib")
