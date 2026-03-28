import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

iris = sns.load_dataset("iris")

# Display first 5 rows
print("First 5 rows of iris dataset:")
print(iris.head())

# Count plot of species
plt.figure(figsize=(8, 5))
sns.countplot(data=iris, x="species")
plt.xticks([0, 1, 2], ["setosa", "versicolor", "virginica"])
sns.despine(left=True)
plt.title("Count of Each Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.show()

#  Histogram of sepal_length with species as hue
plt.figure(figsize=(9, 5))
sns.histplot(data=iris, x="sepal_length", hue="species", bins=12, kde=True)
plt.title("Distribution of Sepal Length by Species")
plt.xlabel("Sepal Length")
plt.ylabel("Frequency")
plt.show()

#  Bar plot for mean sepal_length of each species
plt.figure(figsize=(9, 5))
sns.barplot(data=iris, x="species", y="sepal_length", estimator="mean")
plt.title("Mean Sepal Length by Species")
plt.xlabel("Species")
plt.ylabel("Mean Sepal Length")
plt.show()

#  Bar plot for standard deviation of sepal_length of each species
plt.figure(figsize=(9, 5))
sns.barplot(data=iris, x="species", y="sepal_length", estimator="std")
plt.title("Standard Deviation of Sepal Length by Species")
plt.xlabel("Species")
plt.ylabel("Standard Deviation")
plt.show()

# Horizontal box plots with 3 different palettes
palettes = ["pastel", "Set2", "coolwarm"]

for palette in palettes:
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=iris, x="sepal_length", y="species", palette=palette)
    plt.title(f"Sepal Length Distribution by Species ({palette} palette)")
    plt.xlabel("Sepal Length")
    plt.ylabel("Species")
    plt.show()