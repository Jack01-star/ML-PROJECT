# =====================================================
# HEART DISEASE PREDICTION SYSTEM
# Beginner-Friendly ML Project
# Algorithms:
# 1. Logistic Regression
# 2. SVM
# 3. Random Forest
# =====================================================

# =========================
# IMPORT LIBRARIES
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =========================
# LOAD DATASET
# =========================

df = pd.read_csv(r"C:\Users\yuvra\Downloads\heart_disease_dataset_100_rows.csv")
# =========================
# DISPLAY DATA
# =========================

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# =========================
# EDA (VISUALIZATION)
# =========================

# Heart disease count
sns.countplot(x='target', data=df)
plt.title("Heart Disease Count")
plt.show()

# Correlation heatmap
plt.figure(figsize=(12,8))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix")
plt.show()

# =========================
# FEATURES AND TARGET
# =========================

X = df.drop("target", axis=1)
y = df["target"]

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================
# FEATURE SCALING
# =========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# LOGISTIC REGRESSION
# =========================

print("\n========== Logistic Regression ==========")

lr_model = LogisticRegression()

lr_model.fit(X_train_scaled, y_train)

lr_pred = lr_model.predict(X_test_scaled)

print("Accuracy:",
      accuracy_score(y_test, lr_pred))

print("\nClassification Report:")
print(classification_report(y_test, lr_pred, zero_division=1))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, lr_pred))

# =========================
# SVM MODEL
# =========================

print("\n========== SVM ==========")

svm_model = SVC()

svm_model.fit(X_train_scaled, y_train)

svm_pred = svm_model.predict(X_test_scaled)

print("Accuracy:",
      accuracy_score(y_test, svm_pred))

print("\nClassification Report:")
print(classification_report(y_test, svm_pred, zero_division=1))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, svm_pred))

# =========================
# RANDOM FOREST
# =========================

print("\n========== Random Forest ==========")

rf_model = RandomForestClassifier()

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

print("Accuracy:",
      accuracy_score(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred, zero_division=1))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))


# =========================
# FEATURE IMPORTANCE GRAPH
# =========================

# Get feature importance values
importance = rf_model.feature_importances_

# Feature names
features = X.columns

# Create Graph
plt.figure(figsize=(10,6))

plt.barh(features, importance)

# Labels and Title
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.title("Feature Importance in Heart Disease Prediction")

plt.show()
# =========================
# ACCURACY COMPARISON GRAPH
# =========================

models = [
    'Logistic Regression',
    'SVM',
    'Random Forest'
]

accuracies = [
    accuracy_score(y_test, lr_pred),
    accuracy_score(y_test, svm_pred),
    accuracy_score(y_test, rf_pred)
]

# Create Bar Graph
plt.figure(figsize=(8,5))

plt.bar(models, accuracies)

# Labels and Title
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy Score")
plt.title("Accuracy Comparison of ML Models")

# Show Accuracy Values
for i, v in enumerate(accuracies):
    plt.text(i, v + 0.01, str(round(v, 2)), ha='center')

plt.ylim(0, 1)

plt.show()
# =====================================================
# FINAL HEART DISEASE PREDICTION
# =====================================================

# =====================================================
# FINAL HEART DISEASE PREDICTION
# =====================================================

print("\n===== HEART DISEASE PREDICTION =====")

# User Input
age = float(input("Enter Age: "))
sex = int(input("Sex (1=Male, 0=Female): "))
cp = int(input("Chest Pain Type (0-3): "))
trestbps = float(input("Resting Blood Pressure: "))
chol = float(input("Cholesterol: "))
fbs = int(input("Fasting Blood Sugar >120 (1=True,0=False): "))
restecg = int(input("Rest ECG (0-2): "))
thalach = float(input("Maximum Heart Rate: "))
exang = int(input("Exercise Induced Angina (1=Yes,0=No): "))
oldpeak = float(input("Oldpeak: "))
slope = int(input("Slope (0-2): "))
ca = int(input("Number of Major Vessels (0-3): "))
thal = int(input("Thal (0-3): "))

# Create User Data
user_data = [
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal
]


# =====================================================
# MODERN HEART DISEASE PREDICTION GUI
# =====================================================

import tkinter as tk
from tkinter import messagebox
import pandas as pd

# =========================
# PREDICTION FUNCTION
# =========================

def predict_disease():

    try:
        user_data = [
            float(age_entry.get()),
            int(sex_entry.get()),
            int(cp_entry.get()),
            float(bp_entry.get()),
            float(chol_entry.get()),
            int(fbs_entry.get()),
            int(restecg_entry.get()),
            float(hr_entry.get()),
            int(exang_entry.get()),
            float(oldpeak_entry.get()),
            int(slope_entry.get()),
            int(ca_entry.get()),
            int(thal_entry.get())
        ]

        input_df = pd.DataFrame([user_data], columns=X.columns)

        prediction = rf_model.predict(input_df)

        if prediction[0] == 1:
            result_label.config(
                text="⚠️ HIGH RISK OF HEART DISEASE",
                fg="#ff4d4d"
            )
        else:
            result_label.config(
                text="✅ LOW RISK OF HEART DISEASE",
                fg="#00cc66"
            )

    except:
        messagebox.showerror(
            "Input Error",
            "Please enter all values correctly."
        )

# =========================
# MAIN WINDOW
# =========================

root = tk.Tk()

root.title("Heart Disease Prediction System")
root.geometry("700x750")
root.configure(bg="#0f172a")

# =========================
# TITLE
# =========================

title = tk.Label(
    root,
    text="❤️ Heart Disease Prediction System",
    font=("Helvetica", 24, "bold"),
    bg="#0f172a",
    fg="white"
)

title.pack(pady=20)

subtitle = tk.Label(
    root,
    text="Machine Learning Based Health Analysis",
    font=("Helvetica", 12),
    bg="#0f172a",
    fg="#cbd5e1"
)

subtitle.pack(pady=5)

# =========================
# MAIN FRAME
# =========================

main_frame = tk.Frame(
    root,
    bg="#1e293b",
    bd=0
)

main_frame.pack(pady=20, padx=20, fill="both", expand=True)

# =========================
# LABEL + ENTRY FUNCTION
# =========================

def create_input(label_text):

    frame = tk.Frame(main_frame, bg="#1e293b")
    frame.pack(pady=8)

    label = tk.Label(
        frame,
        text=label_text,
        font=("Arial", 11, "bold"),
        bg="#1e293b",
        fg="white",
        width=35,
        anchor="w"
    )

    label.pack(side="left", padx=10)

    entry = tk.Entry(
        frame,
        font=("Arial", 11),
        width=20,
        bd=2,
        relief="flat"
    )

    entry.pack(side="right", padx=10)

    return entry

# =========================
# INPUT FIELDS
# =========================

age_entry = create_input("Age")
sex_entry = create_input("Sex (1=Male, 0=Female)")
cp_entry = create_input("Chest Pain Type (0-3)")
bp_entry = create_input("Resting Blood Pressure")
chol_entry = create_input("Cholesterol")
fbs_entry = create_input("Fasting Blood Sugar")
restecg_entry = create_input("Rest ECG (0-2)")
hr_entry = create_input("Maximum Heart Rate")
exang_entry = create_input("Exercise Angina")
oldpeak_entry = create_input("Oldpeak")
slope_entry = create_input("Slope (0-2)")
ca_entry = create_input("Major Vessels")
thal_entry = create_input("Thal (0-3)")

# =========================
# PREDICT BUTTON
# =========================

predict_button = tk.Button(
    root,
    text="Predict Heart Disease",
    font=("Arial", 14, "bold"),
    bg="#2563eb",
    fg="white",
    activebackground="#1d4ed8",
    activeforeground="white",
    padx=20,
    pady=10,
    bd=0,
    cursor="hand2",
    command=predict_disease
)

predict_button.pack(pady=20)

# =========================
# RESULT LABEL
# =========================

result_label = tk.Label(
    root,
    text="",
    font=("Helvetica", 18, "bold"),
    bg="#0f172a"
)

result_label.pack(pady=20)

# =========================
# FOOTER
# =========================

footer = tk.Label(
    root,
    text="Developed by Yuvraj Singh using Machine Learning & Tkinter",
    font=("Arial", 10),
    bg="#0f172a",
    fg="#94a3b8"
)

footer.pack(side="bottom", pady=10)

# =========================
# RUN APPLICATION
# =========================

root.mainloop()
# Convert into DataFrame
input_df = pd.DataFrame([user_data], columns=X.columns)

# Prediction using Random Forest
prediction = rf_model.predict(input_df)

# Output
if prediction[0] == 1:
    print("\n⚠️ Patient HAS Heart Disease")
else:
    print("\n✅ Patient DOES NOT HAVE Heart Disease")