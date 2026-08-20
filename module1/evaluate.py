import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = joblib.load("pipeline.joblib")   # load the artifact, no retraining
preds = pipeline.predict(X_test)

print(confusion_matrix(y_test, preds))
print(classification_report(y_test, preds))
