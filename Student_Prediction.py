import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv(
    "C:/Users/vs035/OneDrive/Desktop/Student Prediction/student_data.csv")

# print(df.head())

le = LabelEncoder()

df["Internet"] = le.fit_transform(df["Internet"])
df["Passed"] = le.fit_transform(df["Passed"])
features = ["StudyHours", "Attendance", "PastScore", "SleepHours"]
scaler = StandardScaler()
df_scaled = df.copy()

df_scaled[features] = scaler.fit_transform(df[features])

x = df_scaled[features]
y = df_scaled["Passed"]
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)

model = LogisticRegression()

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("***********************")
print("Classification Report")
print(classification_report(y_test, y_pred))

conf_matrix = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()


print("*****************************")
print("-----------Predict Your Result-----------")
# ...existing code...

print("*****************************")
print("-----------Predict Your Result-----------")
try:
    study_hours = float(input("Enter study hours: "))
    attendance = float(input("Enter attendance: "))
    past_score = float(input("Enter past_score: "))
    sleep_hours = float(input("Enter sleep hours: "))

    user_inpu_df = pd.DataFrame([
        {
            "StudyHours": study_hours,
            "Attendance": attendance,
            "PastScore": past_score,
            "SleepHours": sleep_hours
        }
    ])

    user_inpu_scaled = scaler.transform(user_inpu_df)

    prediction = model.predict(user_inpu_scaled)[0]

    result = "Pass" if prediction == 1 else "Fail"
    print(f"Prediction Based on input: {result}")
except Exception as e:
    print(f"Error: {e}")
