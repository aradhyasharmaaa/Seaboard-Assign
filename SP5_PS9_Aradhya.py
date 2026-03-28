import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

flights = sns.load_dataset("flights")


print("First 5 rows of flights dataset:")
print(flights.head())

# Distribution of passengers by month
plt.figure(figsize=(10, 6))
sns.boxplot(data=flights, x="month", y="passengers")
plt.title("Distribution of Passengers by Month")
plt.xlabel("Month")
plt.ylabel("Passengers")
plt.xticks(rotation=45)
plt.show()

# Lineplot: month vs passengers, year as hue
plt.figure(figsize=(12, 6))
sns.lineplot(data=flights, x="month", y="passengers", hue="year", marker="o")
plt.title("Passengers by Month for Each Year")
plt.xlabel("Month")
plt.ylabel("Passengers")
plt.xticks(rotation=45)
plt.show()

# Average passengers by month
avg_month = flights.groupby("month", as_index=False)["passengers"].mean()
print("Average passengers by month:")
print(avg_month.sort_values("passengers", ascending=False))

plt.figure(figsize=(10, 6))
sns.barplot(data=avg_month, x="month", y="passengers")
plt.title("Average Number of Passengers by Month")
plt.xlabel("Month")
plt.ylabel("Average Passengers")
plt.xticks(rotation=45)
plt.show()

# Seasonal pattern using heatmap
flights_pivot = flights.pivot(index="month", columns="year", values="passengers")

plt.figure(figsize=(12, 8))
sns.heatmap(flights_pivot, cmap="YlGnBu", annot=True, fmt="d")
plt.title("Seasonal Pattern of Flight Passengers")
plt.xlabel("Year")
plt.ylabel("Month")
plt.show()

# Passengers change over the years
avg_year = flights.groupby("year", as_index=False)["passengers"].mean()

plt.figure(figsize=(10, 6))
sns.lineplot(data=avg_year, x="year", y="passengers", marker="o")
plt.title("Average Passengers Over the Years")
plt.xlabel("Year")
plt.ylabel("Average Passengers")
plt.show()