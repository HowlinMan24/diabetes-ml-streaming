RNMP – Laboratory Exercise 3
============================

1. Dataset split:
   python split_dataset.py

2. Offline training:
   spark-submit offline_spark/train.py

3. Start Kafka/Zookeeper (from Lab 1 scripts)

4. Online producer:
   python producer/producer.py

5. Streaming prediction:
   spark-submit online_spark/stream.py

Output predictions are sent to topic: health_data_predicted