
import pandas as pd

# Column names for the dataset
columns = [
    "variance",
    "skewness",
    "curtosis",
    "entropy",
    "class"
]

# Load the dataset
df = pd.read_csv(
    "data/banknote+authentication/data_banknote_authentication.txt",
    header=None,
    names=columns
)

# Display dataset information
print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())
