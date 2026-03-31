from pyspark import SparkConf, SparkContext
from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.sql.functions import col, explode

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
als = ALS(maxIter=20, regParam=0.1, rank=20, userCol="userId", itemCol="movieId", ratingCol="rating", coldStartStrategy="drop")
model = als.fit(training)

# Generate top 12 movie recommendations for user ID 10
user_id_10_recs = model.recommendForUserSubset(ratings.filter(col("userId") == 10), 12)
user_id_10_recs = user_id_10_recs.select("userId", explode("recommendations").alias("recommendation"))
user_id_10_recs = user_id_10_recs.select("userId", col("recommendation.movieId"), col("recommendation.rating"))
user_id_10_recs.show(12, False)

# Generate top 12 movie recommendations for user ID 12
user_id_12_recs = model.recommendForUserSubset(ratings.filter(col("userId") == 12), 12)
user_id_12_recs = user_id_12_recs.select("userId", explode("recommendations").alias("recommendation"))
user_id_12_recs = user_id_12_recs.select("userId", col("recommendation.movieId"), col("recommendation.rating"))
user_id_12_recs.show(12, False)

# Stop Spark context
sc.stop()
