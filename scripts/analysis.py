import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load CSV
df = pd.read_csv("../data/data.csv")

print(df.head())
print(df.info())

# Average Age
average_age = df["Age"].mean()
print("Average Age of Passengers:", average_age)

# Bar Chart: Survival Count
survival_counts = df["Survived"].value_counts()

plt.figure()
survival_counts.plot(kind="bar")
plt.xlabel("Survival Status (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.title("Survival Count on Titanic")
plt.show()

# Scatter Plot
plt.figure()
plt.scatter(df["Age"], df["Fare"])
plt.xlabel("Age")
plt.ylabel("Fare")
plt.title("Age vs Fare Scatter Plot")
plt.show()

# Heatmap
numeric_df = df.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()

plt.figure()
plt.imshow(correlation_matrix)
plt.colorbar()
plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=90)
plt.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
plt.title("Correlation Heatmap of Titanic Dataset")
plt.show()