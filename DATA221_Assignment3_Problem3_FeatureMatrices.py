# Mudit Jindal
# DATA221 Problem 3 - Data Preparation and Train/Test Split

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Load the kidney disease dataset
kidney_disease_dataframe = pd.read_csv("kidney_disease.csv")

# Remove the ID column because it does not help with prediction
kidney_disease_dataframe = kidney_disease_dataframe.drop("id", axis=1)

# Clean the classification column (remove spaces and standardize format)
kidney_disease_dataframe["classification"] = (
    kidney_disease_dataframe["classification"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Convert classification labels to numeric values
# 0 = CKD (positive class)
# 1 = notckd (negative class)
kidney_disease_dataframe["classification"] = kidney_disease_dataframe["classification"].map({
    "ckd": 0,
    "notckd": 1
})

# Keep only numeric columns for machine learning
numeric_kidney_dataframe = kidney_disease_dataframe.select_dtypes(include=[np.number])

# Remove rows where classification mapping failed
numeric_kidney_dataframe = numeric_kidney_dataframe.dropna(subset=["classification"])

# Fill remaining missing numeric values using column means
numeric_kidney_dataframe = numeric_kidney_dataframe.fillna(
    numeric_kidney_dataframe.mean()
)

# Create feature matrix (all columns except classification)
feature_matrix = numeric_kidney_dataframe.drop("classification", axis=1)

# Create label vector (classification column)
label_vector = numeric_kidney_dataframe["classification"]

# Split into training (70%) and testing (30%) datasets
feature_matrix_train, feature_matrix_test, label_vector_train, label_vector_test = train_test_split(
    feature_matrix,
    label_vector,
    test_size=0.3,
    random_state=42
)

print("Training set size:", feature_matrix_train.shape[0])
print("Testing set size:", feature_matrix_test.shape[0])

# COMMENTS:
# We should not train and test a model on the same dataset because
# the model would simply memorize the data instead of learning patterns.
# This would cause overfitting and unrealistic performance results.
# The testing dataset simulates unseen real-world data.
# It allows us to evaluate how well the model generalizes.
# A proper train/test split ensures fair model evaluation.
