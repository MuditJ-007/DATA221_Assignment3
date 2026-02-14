#Mudit Jindal
#DATA 221 Problem 1 - Statistical Measure

import pandas as pd
import numpy as np

# Load the dataset
crime_data_spreadsheet = pd.read_csv("crime1.csv")

# Focus on ViolentCrimesPerPop
violent = crime_data_spreadsheet["ViolentCrimesPerPop"]

# Compute statistics
value_of_my_mean = violent.mean()
value_of_my_median = violent.median()
value_of_my_standardDeviation = violent.std()
value_of_my_minimum = violent.min()
value_of_my_maximum = violent.max()

print("Mean:", value_of_my_mean)
print("Median:", value_of_my_median)
print("Standard Deviation:", value_of_my_standardDeviation)
print("Minimum:", value_of_my_minimum)
print("Maximum:", value_of_my_maximum)

# COMMENTS:
# The mean and median help us understand the center of the distribution.
# If the mean is noticeably larger than the median, the distribution is likely right-skewed.
# If the mean is smaller than the median, it is left-skewed.
# If they are very close, the distribution is approximately symmetric.
# Extreme values aka Outliers (very large or small values) affect the mean more than the median.
# This is because the mean uses all values directly, while the median depends only on order.
# Therefore, the median is more robust to outliers.
