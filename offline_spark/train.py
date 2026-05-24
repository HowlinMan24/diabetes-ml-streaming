from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("DiabetesOffline").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.csv("offline.csv", header=True, inferSchema=True)

label = "Diabetes_binary"
features = [c for c in df.columns if c != label]

assembler = VectorAssembler(inputCols=features, outputCol="vec")
scaler = StandardScaler(inputCol="vec", outputCol="features")

lr = LogisticRegression(labelCol=label)
rf = RandomForestClassifier(labelCol=label)

pipe_lr = Pipeline(stages=[assembler, scaler, lr])
pipe_rf = Pipeline(stages=[assembler, scaler, rf])

evaluator = MulticlassClassificationEvaluator(labelCol=label, metricName="f1")

grid_lr = ParamGridBuilder() \
    .addGrid(lr.regParam, [0.0, 0.1]) \
    .addGrid(lr.maxIter, [20, 50]) \
    .build()

grid_rf = ParamGridBuilder() \
    .addGrid(rf.maxDepth, [5, 10]) \
    .addGrid(rf.numTrees, [30, 50]) \
    .build()

cv_lr = CrossValidator(estimator=pipe_lr, estimatorParamMaps=grid_lr,
                       evaluator=evaluator, numFolds=3)
cv_rf = CrossValidator(estimator=pipe_rf, estimatorParamMaps=grid_rf,
                       evaluator=evaluator, numFolds=3)

lr_model = cv_lr.fit(df)
rf_model = cv_rf.fit(df)

lr_f1 = evaluator.evaluate(lr_model.bestModel.transform(df))
rf_f1 = evaluator.evaluate(rf_model.bestModel.transform(df))

best = lr_model.bestModel if lr_f1 >= rf_f1 else rf_model.bestModel
best.write().overwrite().save("model")

spark.stop()
