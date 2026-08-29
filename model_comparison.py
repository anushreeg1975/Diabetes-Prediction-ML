import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# Load dataset
data = pd.read_csv("diabetes.csv")


# Separate input and output
X = data.drop(columns="Outcome")
Y = data["Outcome"]


# Split data
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)


# Scale data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# Create Logistic Regression model
model = LogisticRegression()

# Train model
model.fit(X_train, Y_train)


# Predict
prediction = model.predict(X_test)


# Calculate accuracy
accuracy = accuracy_score(Y_test, prediction)

print("Logistic Regression Accuracy:", accuracy)
# Create Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=2
)

# Train model
rf_model.fit(X_train, Y_train)

# Predict
rf_prediction = rf_model.predict(X_test)

# Calculate accuracy
rf_accuracy = accuracy_score(Y_test, rf_prediction)

print("Random Forest Accuracy:", rf_accuracy)
print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(Y_test, rf_prediction))

print("\nRandom Forest Classification Report:")
print(classification_report(Y_test, rf_prediction))

# Cross-validation
cv_scores = cross_val_score(
    rf_model,
    X,
    Y,
    cv=5,
    scoring="accuracy"
)

print("\nCross-validation scores:", cv_scores)
print("Average cross-validation accuracy:", cv_scores.mean())   
# Save the trained Random Forest model
# Save the trained Random Forest model
joblib.dump(rf_model, "diabetes_model.pkl")

# Save the scaler
joblib.dump(scaler, "scaler.pkl")

# Save the accuracy
joblib.dump(rf_accuracy, "model_accuracy.pkl")

print("\nRandom Forest model saved successfully!")
print("Scaler saved successfully!")
print("Model accuracy saved successfully!")