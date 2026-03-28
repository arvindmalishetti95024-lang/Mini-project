import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Dataset
# Download dataset from Kaggle (Telco Customer Churn)
# Keep the CSV file in the same folder as this Python file

df = pd.read_csv("Telco-Customer-Churn.csv")

print("Dataset Loaded Successfully!")
print("Shape of dataset:", df.shape)

# 2. Basic Data Overview

print("\nFirst 5 rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())

print("\nMissing Values:\n", df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# 3. Data Cleaning
# Convert TotalCharges column to numeric
# (Because it may contain spaces instead of numbers)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Check missing values after conversion
print("\nMissing values after converting TotalCharges:\n", df.isnull().sum())

# Fill missing values in TotalCharges with median
df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

# Drop customerID (not useful for prediction)
df.drop("customerID", axis=1, inplace=True)

print("\nData Cleaning Done!")
print("Shape after cleaning:", df.shape)

# 4. Data Description

print("\nStatistical Summary:\n", df.describe())

print("\nChurn Value Counts:\n", df["Churn"].value_counts())

# 5. EDA (Exploratory Data Analysis)

# Convert Churn column to numeric for easier analysis
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Churn distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution (Instagram/Facebook Users Leaving)")
plt.xlabel("Churn (1=Left, 0=Active)")
plt.ylabel("Count")
plt.show()

# Churn percentage
churn_rate = df["Churn"].mean() * 100
print(f"\nChurn Rate: {churn_rate:.2f}%")

# Tenure vs Churn
plt.figure(figsize=(7, 5))
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True)
plt.title("Tenure vs Churn (How long users stayed)")
plt.show()

# MonthlyCharges vs Churn
plt.figure(figsize=(7, 5))
sns.boxplot(x="Churn", y="MonthlyCharges", data=df)
plt.title("Monthly Charges vs Churn")
plt.show()

# TotalCharges vs Churn
plt.figure(figsize=(7, 5))
sns.boxplot(x="Churn", y="TotalCharges", data=df)
plt.title("Total Charges vs Churn")
plt.show()

# Correlation Heatmap (numerical columns)
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# 6. Feature Engineering

# Create new feature: Average Monthly Spend
df["AvgMonthlySpend"] = df["TotalCharges"] / (df["tenure"] + 1)

# Create user category based on tenure
df["UserType"] = pd.cut(
    df["tenure"],
    bins=[0, 12, 36, 72],
    labels=["New User", "Medium User", "Old User"]
)

print("\nNew Features Created: AvgMonthlySpend, UserType")

# Convert categorical UserType into string
df["UserType"] = df["UserType"].astype(str)

# 7. Encoding Categorical Variables

categorical_cols = df.select_dtypes(include=["object"]).columns
print("\nCategorical Columns:", categorical_cols)

# One-Hot Encoding
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("\nEncoding Done!")
print("Final dataset shape after encoding:", df_encoded.shape)

# 8. Feature Scaling (Optional but good)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# Scale numeric columns
numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend"]

df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])

print("\nScaling Done!")

# 9. Final Output Dataset Ready for Model Building

print("\nFinal Dataset Ready for Model Building!")
print(df_encoded.head())

# Save cleaned dataset
df_encoded.to_csv("Cleaned_Instagram_Facebook_Churn.csv", index=False)
print("\nCleaned dataset saved as: Cleaned_Instagram_Facebook_Churn.csv")