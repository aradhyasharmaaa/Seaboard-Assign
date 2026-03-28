import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

titanic = sns.load_dataset("titanic")

# Display first 5 rows
print("First 5 rows of titanic dataset:")
print(titanic.head())

#Violin plot: survived vs pclass
plt.figure(figsize=(8, 6))
sns.violinplot(data=titanic, x="pclass", y="survived")
plt.title("Survival Distribution by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Survived")
plt.show()

# Violin plot: survived vs adult_male
plt.figure(figsize=(8, 6))
sns.violinplot(data=titanic, x="adult_male", y="survived")
plt.title("Survival Distribution by Adult Male")
plt.xlabel("Adult Male")
plt.ylabel("Survived")
plt.show()

# Joint plot of fare and age with survived as hue
sns.jointplot(
    data=titanic.dropna(subset=["fare", "age", "survived"]),
    x="fare",
    y="age",
    hue="survived",
    palette=["red", "green"],
    height=8
)
plt.show()

#Pivot table for survival rate by class and gender
pivot_survival = titanic.pivot_table(
    values="survived",
    index="sex",
    columns="pclass",
    aggfunc="mean"
)

print("Pivot table of survival rate by sex and passenger class:")
print(pivot_survival)

#  Heat map of correlations
corr_cols = ["survived", "pclass", "age", "sibsp", "parch", "fare", "adult_male", "alone"]
corr_matrix = titanic[corr_cols].corr()

plt.figure(figsize=(10, 6))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap of Titanic Numeric Variables")
plt.show()