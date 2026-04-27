# -----------------------------------
# Credit Score Classification Program
# -----------------------------------

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------------
# Direct Dataset (No CSV file needed)
# -----------------------------------

data = {
    "Age": [25, 35, 45, 23, 40, 29, 50, 31, 27, 38],
    "Income": [30000, 50000, 70000, 25000, 65000, 40000, 80000, 45000, 35000, 60000],
    "Loan_Amount": [5000, 10000, 15000, 3000, 12000, 7000, 20000, 9000, 6000, 11000],
    "Payment_History": ["Good", "Good", "Bad", "Good", "Bad", "Good", "Bad", "Good", "Good", "Bad"],
    "Credit_Score": ["Low", "Medium", "High", "Low", "High", "Medium", "High", "Medium", "Low", "High"]
}

# Convert dictionary into DataFrame
df = pd.DataFrame(data)

# -----------------------------------
# Preprocessing
# -----------------------------------

# Encode categorical columns
label_encoders = {}

for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# -----------------------------------
# Features and Target
# -----------------------------------

X = df.drop("Credit_Score", axis=1)   # Features
y = df["Credit_Score"]                # Target

# -----------------------------------
# Split Data
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------------
# Feature Scaling
# -----------------------------------

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------------
# Model Training
# -----------------------------------

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# -----------------------------------
# Prediction
# -----------------------------------

y_pred = model.predict(X_test)

# -----------------------------------
# Evaluation
# -----------------------------------

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
