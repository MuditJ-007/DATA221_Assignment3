# Mudit Jindal
# DATA221 Problem 4 - KNN Classifier

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# Load dataset
kidney_dataframe = pd.read_csv("kidney_disease.csv")

# Drop ID column
kidney_dataframe = kidney_dataframe.drop("id", axis=1)

# Clean classification column
kidney_dataframe["classification"] = (
    kidney_dataframe["classification"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Map to numeric labels
kidney_dataframe["classification"] = kidney_dataframe["classification"].map({
    "ckd": 0,
    "notckd": 1
})

# Keep only numeric columns
numeric_kidney_dataframe = kidney_dataframe.select_dtypes(include=[np.number])

# Drop rows where classification became NaN
numeric_kidney_dataframe = numeric_kidney_dataframe.dropna(subset=["classification"])

# Fill remaining missing values
numeric_kidney_dataframe = numeric_kidney_dataframe.fillna(numeric_kidney_dataframe.mean())

# Feature matrix and label vector
feature_matrix = numeric_kidney_dataframe.drop("classification", axis=1)
label_vector = numeric_kidney_dataframe["classification"]

# Train/test split
feature_matrix_train, feature_matrix_test, label_vector_train, label_vector_test = train_test_split(
    feature_matrix, label_vector, test_size=0.3, random_state=42
)

# Scale features
scaler = StandardScaler()
feature_matrix_train = scaler.fit_transform(feature_matrix_train)
feature_matrix_test = scaler.transform(feature_matrix_test)

# Train KNN with k = 5
knn_classifier = KNeighborsClassifier(n_neighbors=5)
knn_classifier.fit(feature_matrix_train, label_vector_train)

# Predict
predicted_labels = knn_classifier.predict(feature_matrix_test)

# Confusion matrix
confusion_mat = confusion_matrix(label_vector_test, predicted_labels)
print("Confusion Matrix:")
print(confusion_mat)

# Metrics
model_accuracy = accuracy_score(label_vector_test, predicted_labels)
model_precision = precision_score(label_vector_test, predicted_labels, pos_label=0)
model_recall = recall_score(label_vector_test, predicted_labels, pos_label=0)
model_f1_score = f1_score(label_vector_test, predicted_labels, pos_label=0)

print("Accuracy:", model_accuracy)
print("Precision:", model_precision)
print("Recall:", model_recall)
print("F1-score:", model_f1_score)

# COMMENTS:
# True Positive means the model correctly predicts that a patient has kidney disease.
# True Negative means the model correctly predicts that a patient does not have kidney disease.
# False Positive means the model predicts disease when the patient is actually healthy.
# False Negative means the model predicts healthy when the patient actually has kidney disease.
# Accuracy alone may not be enough because the dataset may be imbalanced.
# A model could appear accurate while still missing many disease cases.
# Recall is most important because missing a kidney disease case is very serious.
