
import pandas as pd

# Load dataset
columns = [
    "variance",
    "skewness",
    "curtosis",
    "entropy",
    "class"
]

df = pd.read_csv(
    "data/banknote+authentication/data_banknote_authentication.txt",
    header=None,
    names=columns
)

print("Original dataset shape:", df.shape)

# Check duplicates
print("Duplicate rows:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

print("\nAfter removing duplicates:")
print("New dataset shape:", df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check class distribution
print("\nClass distribution:")
print(df["class"].value_counts())

# Save cleaned dataset
df.to_csv("data/cleaned_banknote.csv", index=False)

print("\nCleaned dataset saved successfully!")
