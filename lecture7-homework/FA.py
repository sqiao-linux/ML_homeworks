#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import required libraries
from sklearn.decomposition import FactorAnalysis
from factor_analyzer import FactorAnalyzer
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import pandas as pd
import numpy as np
import seaborn as sns


# In[2]:


# Load the airline passenger satisfcation dataset
passengers = pd.read_csv("passengers.csv")


# In[3]:


# Subset input and output features
X = passengers.iloc[:, :-1]
y = passengers[["Satisfied"]]


# In[4]:


# Display columns
X.columns


# In[5]:


# Display first five instances
X.head()


# In[6]:


# Split the data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=123
)


# In[7]:


# Create data pipeline with the scaler, factor analysis model, and support vector classifier
scaler = StandardScaler()
factor_analysis = FactorAnalysis(rotation="quartimax", n_components=8, random_state=123)
clf = SVC(random_state=123)
pipeline_factor_analysis = Pipeline(
    steps=[("scaler", scaler), ("factor_analysis", factor_analysis), ("clf", clf)]
)


# In[8]:


# Fit the data pipeline to the training set
pipeline_factor_analysis.fit(X_train, np.ravel(y_train))


# In[9]:


# Display accuracy of the classifier using the test set
pipeline_factor_analysis.score(X_test, y_test)


# In[10]:


# Create another data pipeline using the FactorAnalyzer() function
factor_analyzer = FactorAnalyzer(rotation="varimax", n_factors=6)
pipeline_factor_analyzer = Pipeline(
    steps=[("scaler", scaler), ("factor_analyzer", factor_analyzer), ("clf", clf)]
)


# In[11]:


# Fit the data pipeline that uses FactorAnalyzer to the training set
pipeline_factor_analyzer.fit(X_train, np.ravel(y_train))


# In[12]:


# Display accuracy of the classifier using the test set
print(pipeline_factor_analyzer.score(X_test, y_test))


# In[13]:


# Create a matrix of factor loadings
loadings = pd.DataFrame(
    factor_analyzer.loadings_,
    columns=["FA1", "FA2", "FA3", "FA4", "FA5", "FA6"],
    index=X.columns,
)


# In[14]:


# Display the factor loadings
print(np.round(loadings, 4))

