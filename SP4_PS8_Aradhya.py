import seaborn as sns
import matplotlib.pyplot as plt

iris = sns.load_dataset("iris")

selected_cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

# Pair plot
sns.pairplot(iris[selected_cols + ["species"]], hue="species")
plt.show()

# PairGrid
g = sns.PairGrid(iris[selected_cols + ["species"]], hue="species")
g.map_diag(sns.histplot)
g.map_upper(sns.scatterplot)
g.map_lower(sns.kdeplot)
g.add_legend()
plt.show()