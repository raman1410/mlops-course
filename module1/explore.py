import pandas as pd
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer(as_frame=True)
df = data.frame

print(df.shape)
print(df.head(3))
print(df["target"].value_counts())
print(df.isnull().sum().sum())
