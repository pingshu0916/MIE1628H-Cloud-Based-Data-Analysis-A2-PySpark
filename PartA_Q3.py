from pyspark import SparkConf, SparkContext


# Initialize Spark Context
conf = SparkConf().setMaster("local[*]").setAppName("WordCount")
sc = SparkContext(conf=conf)

file_path = "./shakespeare-1.txt"
lines = sc.textFile(file_path)

target_words = ["Shakespeare", "When", "Lord", "Library", "GUTENBERG", "WILLIAM", "COLLEGE", "WORLD"]

word_counts = lines.flatMap(lambda line: line.split(" ")) \
                   .map(lambda word: word.strip(",.?!:;\"'")) \
                   .filter(lambda word: word in target_words) \
                   .map(lambda word: (word, 1)) \
                   .reduceByKey(lambda a, b: a + b) \
                   .collect()

for word, count in word_counts:
    print(f"{word}: {count}")

# Close Spark Context
sc.stop()
