import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
df = pd.read_excel('Assessment (Responses 1).xlsx', sheet_name='Form Responses 1')

# Data Preparation
platforms = ['Amazon Prime Video', 'Netflix', 'Jio Hotstar', 'Sony Liv', 'Zee 5']
for platform in platforms:
    col = f"How satisfied are you with your streaming service? (1 being worst & 5 being best ) [{platform}]"
    df[col] = pd.to_numeric(df[col], errors='coerce')

satisfaction_cols = [f"How satisfied are you with your streaming service? (1 being worst & 5 being best ) [{platform}]" 
                    for platform in platforms]
df['Overall_Satisfaction'] = df[satisfaction_cols].mean(axis=1)

# Define binary churn variable
# Low satisfaction (<= 2.5) → "Churn"
# Medium & High (> 2.5) → "No Churn"
df['Churn'] = np.where(df['Overall_Satisfaction'] <= 2.5, "Churn", "No_Churn")

# Feature Engineering
le = LabelEncoder()
df['Gender_Encoded'] = le.fit_transform(df['Gender'])
df['Subscription_Type'] = le.fit_transform(
    df['Is your subscription for the streaming platform billed on a monthly or yearly basis?']
)

hours_mapping = {
    'Less than 5 hrs': 2.5,
    '5-10 hrs': 7.5,
    '10-15 hrs': 12.5,
    '15-20 hrs': 17.5,
    '20+ hrs': 25
}
df['Viewing_Hours'] = df['Generally how many hours each week do you spend to view content on this streaming service?'].map(hours_mapping)

for platform in platforms:
    df[f'Uses_{platform.replace(" ", "_")}'] = df[
        f'What is your preferred streaming service for viewing content? [{platform}]'
    ].notna().astype(int)

content_types = ['Movies & Original series', 'Documentaries & Docuseries']
for content in content_types:
    df[f'Watches_{content.split("&")[0].strip().replace(" ", "_")}'] = df[
        f'What kind of content do you tend to watch the most often? [{content}]'
    ].notna().astype(int)

# Features and target
features = [
    'Age',
    'Gender_Encoded',
    'Subscription_Type',
    'Viewing_Hours',
    'Uses_Amazon_Prime_Video',
    'Uses_Netflix',
    'Watches_Movies',
    'Watches_Documentaries'
]

X = df[features].fillna(df[features].mean())
y = df['Churn']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Handle imbalance with SMOTE
smote = SMOTE(random_state=42, k_neighbors=1)
X_res, y_res = smote.fit_resample(X_train, y_train)

# Hyperparameter tuning
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [4, 6, 8, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2']
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_res, y_res)
print("Best Parameters Found:", grid_search.best_params_)

# Train model with best parameters
best_rf = grid_search.best_estimator_
y_pred = best_rf.predict(X_test)

# Evaluation
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
plt.figure(figsize=(6,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
            xticklabels=best_rf.classes_, yticklabels=best_rf.classes_)
plt.title("Confusion Matrix - Random Forest (Churn Prediction)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Feature Importance
importances = best_rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(8,6))
plt.bar(range(len(features)), importances[indices], align="center")
plt.xticks(range(len(features)), [features[i] for i in indices], rotation=45, ha="right")
plt.title("Feature Importance - Random Forest (Churn Prediction)")
plt.tight_layout()
plt.show()



'''import pandas as pd

df = pd.read_excel('Assessment (Responses 1).xlsx', sheet_name='Form Responses 1')

print(df.columns) 







import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_excel('Assessment (Responses 1).xlsx', sheet_name='Form Responses 1')

# Encode categorical variables
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col].astype(str))

# Features and target
X = df.drop("Churn", axis=1)   # replace "Churn" with your actual target column name
y = df["Churn"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Logistic Regression with class weights
log_reg = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)

# Cross-validation (5-fold)
cv_scores = cross_val_score(log_reg, X_train, y_train, cv=5, scoring="accuracy")
print("Cross-validation accuracy scores:", cv_scores)
print("Mean CV accuracy:", cv_scores.mean())

# Train and evaluate
log_reg.fit(X_train, y_train)
y_pred = log_reg.predict(X_test)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))'''
















