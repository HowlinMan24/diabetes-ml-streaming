import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/diabetes_binary_health_indicators_BRFSS2015.csv")

train, test = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["Diabetes_binary"]
)

train.to_csv("offline.csv", index=False)
test.to_csv("online.csv", index=False)
