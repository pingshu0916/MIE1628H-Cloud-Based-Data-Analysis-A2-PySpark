from pyspark import SparkConf, SparkContext
from pyspark.sql import SparkSession
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.recommendation import ALS

# Initialize Spark context and SparkSession
conf = SparkConf().setAppName("RecommenderSystem").setMaster("local[*]")
sc = SparkContext(conf=conf)
spark = SparkSession(sc)

# Read data
file_path = "./movies.csv"
ratings = spark.read.csv(file_path, header=True, inferSchema=True)

# Split the dataset into train and test sets with different combinations
splits = [(0.7, 0.3), (0.8, 0.2)]
results = []

for train_ratio, test_ratio in splits:
    # Split the data
    (training, test) = ratings.randomSplit([train_ratio, test_ratio])

    # Build ALS model
    als = ALS(maxIter=10, regParam=0.1, userCol="userId", itemCol="movieId", ratingCol="rating",
              coldStartStrategy="drop")
    model = als.fit(training)

    # Make predictions on test set
    predictions = model.transform(test)

    # Evaluate model with RMSE
    evaluator_rmse = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
    rmse = evaluator_rmse.evaluate(predictions)

    # Evaluate model with MAE
    evaluator_mae = RegressionEvaluator(metricName="mae", labelCol="rating", predictionCol="prediction")
    mae = evaluator_mae.evaluate(predictions)

    results.append((train_ratio, test_ratio, rmse, mae))

# Display the results
for train_ratio, test_ratio, rmse, mae in results:
    print(f"Train/Test split: {train_ratio * 100:.0f}/{test_ratio * 100:.0f} - RMSE: {rmse:.3f} - MAE: {mae:.3f}")

# Stop Spark context
sc.stop()
