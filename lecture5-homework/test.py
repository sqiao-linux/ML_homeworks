# Import packages and functions
import warnings
warnings.simplefilter("ignore")
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import KFold

# Load the dry beans dataset
beans = pd.read_csv("Dry_Bean_Data.csv")

# Create input and output feature sets
X = beans[["Extent", "Eccentricity"]]
y = beans[["Class"]]

# Scale the input features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Define a set of 5 cross-validation folds
kf = KFold(n_splits=5, random_state=70, shuffle=True)

# Initialize the linear discriminant analysis model with two components
LDAmodel = LinearDiscriminantAnalysis(n_components=2)

# Fit linear discriminant analysis model with cross-validation
modelLDAResults = cross_validate(LDAmodel, X, np.ravel(y), cv=kf)

LDABeanScores = modelLDAResults["test_score"]

# View accuracy for each fold
print("Linear discriminant analysis scores:", LDABeanScores.round(3))

# Calculate descriptive statistics
print("Mean:", LDABeanScores.mean().round(3))
print("SD:", LDABeanScores.std().round(3))

# Initialize the Gaussian naive Bayes model
beansNB = GaussianNB()

# Fit Gaussian naive Bayes model with 10-fold cross-validation
modelNBResults = cross_validate(beansNB, X_scaled, np.ravel(y), cv=kf)

NBscores = modelNBResults["test_score"]

# View accuracy for each fold
print("Gaussian naive Bayes scores:", NBscores.round(3))

# Calculate descriptive statistics
print("Mean:", NBscores.mean().round(3))
print("SD:", NBscores.std().round(3))