
import joblib
import pandas as pd

# Load the trained Decision Tree model
model = joblib.load("banknote_model.pkl")

print("BANKNOTE AUTHENTICATION PREDICTION")
print("-" * 40)

# Take all four feature values
variance = float(input("Enter variance: "))
skewness = float(input("Enter skewness: "))
curtosis = float(input("Enter curtosis: "))
entropy = float(input("Enter entropy: "))

# Create input DataFrame
new_data = pd.DataFrame(
    [[variance, skewness, curtosis, entropy]],
    columns=["variance", "skewness", "curtosis", "entropy"]
)

# Make prediction
prediction = model.predict(new_data)

print("\nPrediction Result:")
print("Predicted Class:", prediction[0])

print("\nPrediction completed successfully!")
