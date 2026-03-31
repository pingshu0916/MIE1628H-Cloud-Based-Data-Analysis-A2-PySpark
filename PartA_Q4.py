from pyspark import SparkConf, SparkContext


# Initialize Spark Context
conf = SparkConf().setMaster("local[*]").setAppName("TopBottomWords")
sc = SparkContext(conf=conf)

file_path = "./shakespeare-1.txt"
lines = sc.textFile(file_path)

word_counts = lines.flatMap(lambda line: line.replace(".", " ").replace("*", "").split(" ")) \
                   .map(lambda word: word.strip(",.?!:;\"'").lower()) \
                   .filter(lambda word: word != "") \
                   .map(lambda word: (word, 1)) \
                   .reduceByKey(lambda a, b: a + b) \
                   .cache()

top_15_words = word_counts.takeOrdered(15, key=lambda x: -x[1])
bottom_15_words = word_counts.takeOrdered(15, key=lambda x: x[1])


print("Top 15 words:")
for word, count in top_15_words:
    print(f"{word}: {count}")

print("\nBottom 15 words:")
for word, count in bottom_15_words:
    print(f"{word}: {count}")

# Close Spark Context
sc.stop()
