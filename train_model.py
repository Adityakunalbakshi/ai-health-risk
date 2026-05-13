import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("health_data.csv")

# Features and target
X = data[["age", "bp", "glucose", "bmi", "cholesterol"]]
y = data["risk"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
with open("health_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained successfully")