# Activity Steps:
# Step 1: Load the Dataset (5 minutes)
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Load CSV
data = pd.read_csv(".\\breast_cancer_data.csv") 
# Step 2: Preprocessing (10 minutes)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

# Encode target (M=1, B=0)
le = LabelEncoder()
data['diagnosis'] = le.fit_transform(data['diagnosis'])



# Features and target
X = data.drop(['id', 'diagnosis', 'Unnamed: 32'], axis=1)  # remove irrelevant columns
y = data['diagnosis']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# Step 3: Train Logistic Regression Model (10 minutes)
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


# Save model
joblib.dump(model, "cancer_prediction.pkl")
print("✅ Model saved as cancer_prediction.pkl")
