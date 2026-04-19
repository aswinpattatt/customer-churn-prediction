# Streaming Platform Churn Prediction

## Overview
This project predicts customer churn for streaming platforms using machine learning techniques. It leverages user satisfaction, viewing behavior, and content preferences to identify users likely to churn.

## Objectives
- Predict customer churn based on user behavior
- Handle class imbalance in churn data
- Identify key factors influencing churn

## Tools & Technologies
- Python
- Pandas, NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Matplotlib, Seaborn

## Dataset
- Collected survey-based dataset on streaming platform usage
- Platforms included: Netflix, Amazon Prime Video, Jio Hotstar, Sony Liv, Zee5

## Methodology

### Data Preprocessing
- Converted satisfaction scores into numeric format
- Created **Overall Satisfaction score**
- Defined churn:
  - ≤ 2.5 → Churn
  - > 2.5 → No Churn

### Feature Engineering
- Encoded categorical variables (Gender, Subscription Type)
- Mapped viewing hours into numerical values
- Created binary features for:
  - Platform usage (Netflix, Prime Video, etc.)
  - Content preferences (Movies, Documentaries)

### Model Building
- Train-test split (70-30)
- Handled class imbalance using **SMOTE**
- Applied **Random Forest Classifier**
- Performed hyperparameter tuning using **GridSearchCV**

### Evaluation Metrics
- Accuracy
- Precision, Recall, F1-score
- Confusion Matrix

## Results
- Achieved strong classification performance using tuned Random Forest model
- Balanced class prediction using SMOTE
- Generated confusion matrix for model evaluation

## Key Insights
- Viewing hours and platform preference influence churn behavior
- Satisfaction levels are strong indicators of retention
- Content type consumption impacts user loyalty

## Visualizations
- Confusion Matrix heatmap
- Feature Importance chart

## Future Improvements
- Try advanced models like XGBoost
- Deploy model using Streamlit
- Integrate real-time user data
