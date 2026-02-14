# Mudit Jindal
# DATA221 Problem 5 - KNN Models

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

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

# Test different k values
k_values_list = [1, 3, 5, 7, 9]
accuracy_results_list = []

for k_value in k_values_list:
    knn_model = KNeighborsClassifier(n_neighbors=k_value)
    knn_model.fit(feature_matrix_train, label_vector_train)
    predicted_test_labels = knn_model.predict(feature_matrix_test)
    test_accuracy = accuracy_score(label_vector_test, predicted_test_labels)
    accuracy_results_list.append((k_value, test_accuracy))

# Create results table
accuracy_results_dataframe = pd.DataFrame(
    accuracy_results_list,
    columns=["k_value", "test_accuracy"]
)

print(accuracy_results_dataframe)

# Find best k
best_k_row = accuracy_results_dataframe.loc[
    accuracy_results_dataframe["test_accuracy"].idxmax()
]
print("Best k value:")
print(best_k_row)

# COMMENTS:
# Changing k affects how flexible the model is.
# Small k values make the model sensitive to noise.
# This can cause overfitting because it memorizes training data.
# Large k values smooth predictions too much.
# This can cause underfitting because important patterns are ignored.
