
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/cleaned_banknote.csv")

sns.set_style("whitegrid")

# 1. Class Distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="class")
plt.title("Banknote Class Distribution")
plt.xlabel("Class")
plt.ylabel("Number of Records")
plt.savefig("data/class_distribution.png", bbox_inches="tight")
plt.close()

# 2. Feature Histograms
features = ["variance", "skewness", "curtosis", "entropy"]

df[features].hist(
    figsize=(12, 8),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Distribution of Banknote Features")
plt.tight_layout()
plt.savefig("data/feature_histograms.png", bbox_inches="tight")
plt.close()

# 3. Feature Boxplots
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for ax, column in zip(axes.flatten(), features):
    sns.boxplot(data=df, x=column, ax=ax)
    ax.set_title(f"Boxplot of {column}")

plt.tight_layout()
plt.savefig("data/feature_boxplots.png", bbox_inches="tight")
plt.close()

# 4. Correlation Heatmap
plt.figure(figsize=(9, 6))

correlation = df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("data/correlation_heatmap.png", bbox_inches="tight")
plt.close()

print("All four visualizations saved successfully!")

# Display all four charts
plt.show()
