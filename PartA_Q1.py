from pyspark import SparkConf, SparkContext


# Initialize Spark Context
conf = SparkConf().setMaster("local[*]").setAppName("CountOddEven")
sc = SparkContext(conf=conf)


# Read the file
file_path = "./integer.txt"
numbers = sc.textFile(file_path)

# Convert to integer
nums = numbers.map(lambda x: x.strip()).filter(lambda x: x.isdigit()).map(lambda x: int(x))

# Count
odd_count = nums.filter(lambda x: x % 2 != 0).count()
even_count = nums.filter(lambda x: x % 2 == 0).count()

# Output the result
print("Count of Odd: ", odd_count)
print("Count of Even: ", even_count)

# Close Spark Context
sc.stop()
