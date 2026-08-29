# 🩺 Diabetes Prediction using Machine Learning

## 📌 Project Overview

This project is a machine learning-based diabetes prediction system that predicts whether a person is likely to have diabetes based on medical and demographic features.

A Random Forest classification model is used for prediction, and the trained model is integrated into an interactive Streamlit web application.

## 🎯 Objective

The objective of this project is to:

- Build a machine learning classification model
- Perform data preprocessing and train-test splitting
- Compare different machine learning algorithms
- Evaluate model performance using multiple metrics
- Build an interactive web application for predictions

## 📊 Dataset

The dataset contains the following features:

- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

The target variable is:

- Outcome
  - `0` → Not diabetic
  - `1` → Diabetic

## 🤖 Machine Learning Models

The following models were compared:

1. Support Vector Machine (SVM)
2. Logistic Regression
3. Random Forest

### Model Comparison

| Model | Test Accuracy |
|---|---:|
| SVM | 75.32% |
| Logistic Regression | 74.03% |
| Random Forest | 88.96% |

Random Forest achieved the best test accuracy among the models evaluated.

## 🌳 Final Model

The final model used in the application is:

**Random Forest Classifier**

### Performance

- Test Accuracy: **88.96%**
- 5-Fold Cross-Validation Accuracy: **87.37%**
- Class 1 Precision: **85%**
- Class 1 Recall: **83%**
- Class 1 F1-Score: **84%**

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib

## 🔄 Machine Learning Workflow

```text
Dataset
   ↓
Data Preprocessing
   ↓
Train-Test Split
   ↓
Feature Scaling
   ↓
Model Training
   ↓
Model Comparison
   ↓
Random Forest Selection
   ↓
Model Evaluation
   ↓
Save Trained Model
   ↓
Streamlit Web Application
   ↓
User Input
   ↓
Diabetes Prediction