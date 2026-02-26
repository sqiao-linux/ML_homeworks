#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import RocCurveDisplay
from sklearn.metrics import roc_auc_score
from mlxtend.plotting import plot_decision_regions

import warnings
warnings.simplefilter("ignore")


# In[2]:


# Load the diabetes dataset
diabetes = pd.read_csv("diabetesNHANES.csv")

# Take a random sample of 100 rows
df = diabetes.sample(n=100, random_state=1234)
df.head()


# ## Binary outcome, two input features

# In[3]:


# Define input features and output features
X = df[["glucose", "cholesterol"]]
y = df[["outcome"]]

# Scale the input features
scaler = StandardScaler()
X = scaler.fit_transform(X)


# In[4]:


# Initialize and fit a LDA model
ldaModel = LinearDiscriminantAnalysis()
ldaModel.fit(X, np.ravel(y))


# In[5]:


# Confusion matrix plot for ldaModel
ConfusionMatrixDisplay.from_estimator(ldaModel, X, y)
plt.show()


# In[6]:


# Decision boundary plot for ldaModel
plot_decision_regions(X, np.ravel(y), clf=ldaModel)
plt.show()


# In[7]:


# Initialize and fit a Gaussian naive Bayes model
gnbModel = GaussianNB()
gnbModel.fit(X, np.ravel(y))


# In[8]:


# Confusion matrix plot for gnbModel
ConfusionMatrixDisplay.from_estimator(gnbModel, X, y)
plt.show()


# In[9]:


# Decision boundary plot for gnbModel
plot_decision_regions(X, np.ravel(y), clf=gnbModel)
plt.show()


# In[10]:


# ROC curves for both ldaModel and gnbModel

# ROC curve for ldaModel
lda_plot = RocCurveDisplay.from_estimator(ldaModel, X, y, linewidth=3)

# ROC curve for gnbModel, added to lda_plot by adding ax=lda_plot.ax_
gnb_plot = RocCurveDisplay.from_estimator(
    gnbModel, X, y, ax=lda_plot.ax_, linewidth=1.5
)
plt.show()


# In[11]:


# Compute AUC for ldaModel
ldaAUC = roc_auc_score(y, ldaModel.predict_proba(X)[:, 1])
print("LDA AUC = ", ldaAUC)

# Compute AUC for gnbModel
gnbAUC = roc_auc_score(y, gnbModel.predict_proba(X)[:, 1])
print("GaussianNB AUC = ", gnbAUC)


# ## Multi-class outcome, two input features

# In[12]:


# Create integer-valued diabetes
df["diabetes_int"] = df["diabetes"].replace({"no" : int(0), "pre" : int(1), "yes" : int(2)}).infer_objects(copy=False)

# Define input features and output features
X = df[["glucose", "cholesterol"]]
yMC = df[["diabetes_int"]]

# Scale the input features
scaler = StandardScaler()
X = scaler.fit_transform(X)


# In[13]:


# Initialize and fit a k-nearest neighbors model
knnModel = KNeighborsClassifier(n_neighbors=7)
knnModel.fit(X, np.ravel(yMC))


# In[14]:


# Confusion matrix plot for knnModel
ConfusionMatrixDisplay.from_estimator(knnModel, X, yMC)
plt.show()


# In[15]:


# Plot decision boundary regions
p = plot_decision_regions(X, np.ravel(yMC), clf=knnModel)

# Add title and axis labels
p.set_title("KNN model decision boundary plot", fontsize=16)
p.set_xlabel("Standardized glucose", fontsize=14)
p.set_ylabel("Standardized cholesterol", fontsize=14)

# Add legend
L = plt.legend(title="Observed class")
L.get_texts()[0].set_text("Nondiabetic")
L.get_texts()[1].set_text("Prediabetic")
L.get_texts()[2].set_text("Diabetic")

plt.show()


# ## Logistic regression model, binary outcome

# In[16]:


# Define input features and output features
X = df[["glucose", "cholesterol"]]
y = df[["outcome"]]

# Scale the input features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Initialize and fit a logistic regression model
LRModel = LogisticRegression(penalty=None)
LRModel.fit(X, np.ravel(y))


# ### Add code below to generate plots for the fitted logistic regression model

# In[17]:




