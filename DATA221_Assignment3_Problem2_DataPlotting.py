#Mudit Jindal
#DATA221 Problem 2 - Data Plotting
import pandas as pd
import matplotlib.pyplot as plt

# Load crime dataset
crime = pd.read_csv("crime1.csv")

violent = crime["ViolentCrimesPerPop"]

# Histogram
plt.figure()
plt.hist(violent, bins=20)
plt.title("Histogram of Violent Crimes Per Population")
plt.xlabel("Violent Crimes Per Population")
plt.ylabel("Frequency")
plt.show()

# Boxplot
plt.figure()
plt.boxplot(violent)
plt.title("Boxplot of Violent Crimes Per Population")
plt.ylabel("Violent Crimes Per Population")
plt.show()

# COMMENTS:
# The histogram shows how violent crime values are distributed.
# It helps identify where most values are concentrated.
# If one side stretches farther, the data is skewed.
# The box plot shows the median as the line inside the box.
# The box represents the middle 50% of the data.
# Points outside the whiskers indicate potential outliers.
# If such points appear, it suggests extreme crime values exist.
