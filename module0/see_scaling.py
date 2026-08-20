from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer(as_frame=True)
X = data.data

print("BEFORE scaling — first 5 rows, just two columns:")
print(X[["mean radius", "mean area"]].head())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

import pandas as pd
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

print()
print("AFTER scaling — same two columns:")
print(X_scaled_df[["mean radius", "mean area"]].head())
