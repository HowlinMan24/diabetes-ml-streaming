import json
import time

import pandas as pd
from kafka import KafkaProducer

producer = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda v: json.dumps(v).encode("utf-8")
)

df = pd.read_csv("online.csv")
df = df.drop(columns=["Diabetes_binary"])

for _, row in df.iterrows():
    producer.send("health_data", row.to_dict())
    time.sleep(0.05)

producer.flush()
producer.close()
