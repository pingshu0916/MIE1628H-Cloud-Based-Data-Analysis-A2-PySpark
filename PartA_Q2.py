from pyspark import SparkConf, SparkContext


# Initialize Spark Context
conf = SparkConf().setMaster("local[*]").setAppName("SalarySum")
sc = SparkContext(conf=conf)

file_path = "./salary.txt"
lines = sc.textFile(file_path)


department_salaries = lines.map(
    lambda line: line.split(" ")
).map(lambda parts: (parts[0].strip(), float(parts[1].strip())))


salary_sums = department_salaries.reduceByKey(lambda x, y: x + y)


# Output the result
results = salary_sums.collect()
for department, total_salary in results:
    print(f"Department: {department}, Sum of salary: {total_salary}")

# Close Spark Context
sc.stop()
