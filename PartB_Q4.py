from pyspark import SparkConf, SparkContext
from pyspark.sql import SparkSession
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

# Initialize Spark context and SparkSession
conf = SparkConf().setAppName("RecommenderSystem").setMaster("local[*]")
sc = SparkContext(conf=conf)
spark = SparkSession(sc)

# Read data
file_path = "./movies.csv"
ratings = spark.read.csv(file_path, header=True, inferSchema=True)

# Split the dataset into train and test sets
(training, test) = ratings.randomSplit([0.8, 0.2])

# Build ALS model
als = ALS(userCol="userId", itemCol="movieId", ratingCol="rating", coldStartStrategy="drop")

# Define parameter grid for tuning
param_grid = (ParamGridBuilder()
              .addGrid(als.rank, [10, 20, 30])
              .addGrid(als.maxIter, [10, 20])
              .addGrid(als.regParam, [0.01, 0.1, 1.0])
              .build())

# Define evaluator
evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")

# Define cross-validator
crossval = CrossValidator(estimator=als,
                          estimatorParamMaps=param_grid,
                          evaluator=evaluator,
                          numFolds=5)  # use 5-fold cross-validation

# Run cross-validation to choose the best model
cv_model = crossval.fit(training)

# Make predictions on test set with the best model
best_model = cv_model.bestModel
predictions = best_model.transform(test)

# Evaluate the best model
rmse = evaluator.evaluate(predictions)
print(f"Best model RMSE: {rmse:.3f}")

# Show the best parameters
print("Best rank:", best_model._java_obj.parent().getRank())
print("Best maxIter:", best_model._java_obj.parent().getMaxIter())
print("Best regParam:", best_model._java_obj.parent().getRegParam())

# Stop Spark context
sc.stop()
