import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load dataset
mpg = sns.load_dataset("mpg")

# Display first 5 rows
print("First 5 rows of mpg dataset:")
print(mpg.head())

# Drop missing values where needed
mpg_clean = mpg.dropna(subset=["mpg", "horsepower", "displacement", "origin", "model_year", "cylinders"])

# 1. Strip plot of mpg vs model_year with origin as hue
plt.figure(figsize=(10, 6))
sns.stripplot(data=mpg_clean, x="model_year", y="mpg", hue="origin", jitter=True)
plt.title("MPG by Model Year and Origin")
plt.xlabel("Model Year")
plt.ylabel("MPG")
plt.legend(title="Origin")
plt.show()

# 2. KDE plot for mpg and cylinders
plt.figure(figsize=(8, 6))
sns.kdeplot(data=mpg_clean, x="cylinders", y="mpg", fill=True, cmap="viridis")
plt.title("KDE Plot of MPG and Cylinders")
plt.xlabel("Cylinders")
plt.ylabel("MPG")
plt.show()

# 3. Scatterplot of displacement vs horsepower with origin as hue
plt.figure(figsize=(10, 6))
sns.scatterplot(data=mpg_clean, x="displacement", y="horsepower", hue="origin")
plt.title("Displacement vs Horsepower by Origin")
plt.xlabel("Displacement")
plt.ylabel("Horsepower")
plt.show()

# 4. Rugplot for displacement and horsepower with origin as hue
plt.figure(figsize=(10, 6))
sns.scatterplot(data=mpg_clean, x="displacement", y="horsepower", hue="origin", alpha=0.6)
sns.rugplot(data=mpg_clean, x="displacement", hue="origin", height=0.05)
sns.rugplot(data=mpg_clean, y="horsepower", hue="origin", height=0.05)
plt.title("Rugplot of Displacement and Horsepower by Origin")
plt.xlabel("Displacement")
plt.ylabel("Horsepower")
plt.show()