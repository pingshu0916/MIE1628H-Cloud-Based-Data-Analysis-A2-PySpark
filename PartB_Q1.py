from pyspark import SparkConf, SparkContext
from pyspark.sql import SparkSession
from pyspark.sql.functions import desc, round

# Initialize Spark context and SparkSession
conf = SparkConf().setAppName("TopMoviesAndUsers").setMaster("local[*]")
sc = SparkContext(conf=conf)
spark = SparkSession(sc)

# Read data
file_path = "./movies.csv"
ratings = spark.read.csv(file_path, header=True, inferSchema=True)

# Calculate top 12 movies with the highest average ratings
top_movies = ratings.groupBy("movieId").avg("rating").withColumnRenamed("avg(rating)", "avg_rating").withColumn("avg_rating", round("avg_rating", 3)).orderBy(desc("avg_rating")).limit(12)
top_movies.show()

# Calculate top 12 users who provided the highest average ratings
top_users = ratings.groupBy("userId").avg("rating").withColumnRenamed("avg(rating)", "avg_rating").withColumn("avg_rating", round("avg_rating", 3)).orderBy(desc("avg_rating")).limit(12)
top_users.show()

# Stop Spark context
sc.stop()
