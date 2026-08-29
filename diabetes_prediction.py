import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# ==========================================
# 1. LOAD DATASET
# ==========================================

diabetes_dataset = pd.read_csv("diabetes.csv")


# ==========================================
# 2. SEPARATE FEATURES AND TARGET
# ==========================================

X = diabetes_dataset.drop(columns="Outcome")
Y = diabetes_dataset["Outcome"]


# ==========================================
# 3. SPLIT DATA INTO TRAINING AND TESTING
# ==========================================

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)


# ==========================================
# 4. STANDARDIZE THE DATA
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ==========================================
# 5. CREATE SVM MODEL
# ==========================================

classifier = svm.SVC(kernel="linear")


# ==========================================
# 6. TRAIN THE MODEL
# ==========================================

classifier.fit(X_train, Y_train)


# ==========================================
# 7. CHECK TRAINING ACCURACY
# ==========================================

X_train_prediction = classifier.predict(X_train)

training_data_accuracy = accuracy_score(
    Y_train,
    X_train_prediction
)

print("Training Accuracy:", training_data_accuracy)


# ==========================================
# 8. CHECK TESTING ACCURACY
# ==========================================

X_test_prediction = classifier.predict(X_test)

test_data_accuracy = accuracy_score(
    Y_test,
    X_test_prediction
)

print("Testing Accuracy:", test_data_accuracy)

cm = confusion_matrix(Y_test, X_test_prediction)

print("Confusion Matrix:")
print(cm)

print("Classification Report:")
print(classification_report(Y_test, X_test_prediction))

# ==========================================
# 9. PREDICT A NEW PERSON
# ==========================================

input_data = pd.DataFrame([(
    1,
    126,
    88,
    36,
    108,
    38.5,
    0.349,
    49
)], columns=X.columns)


std_data = scaler.transform(input_data)

prediction = classifier.predict(std_data)


if prediction[0] == 0:
    print("The person is not diabetic")
else:
    print("The person is diabetic")