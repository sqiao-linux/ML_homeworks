#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import required libraries
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# In[2]:


# Load a subset with 1000 instances of the MNIST digits dataset
digits = pd.read_csv("https://static-resources.zybooks.com/MachineLearning/digits.csv")
digits_sample = digits.sample(7000, random_state=246)


# In[3]:


# Subset input and output features
X = digits_sample.iloc[:, :-1]
y = digits_sample[["class"]]


# In[4]:


# Split the data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1234
)


# In[5]:


# Create a pipeline that fits an SVC model to training data
clf = SVC(class_weight="balanced")
clf.fit(X_train, np.ravel(y_train))


# In[6]:


# Display accuracy of the classifier using the test set
clf.score(X_test, y_test)


# In[7]:


# Create a principal component analysis model with 64 components
pca_64 = PCA(n_components=64)
scaler = StandardScaler()
pipeline_pca_64 = Pipeline(steps=[("scaler", scaler), ("pca_64", pca_64), ("clf", clf)])
pipeline_pca_64.fit(X_train, np.ravel(y_train))


# In[8]:


# Scree plot
plt.plot(pca_64.explained_variance_)
plt.xlabel("Components", size=14)
plt.ylabel("Explained variance", size=14)


# In[9]:


# Create a principal component analysis model with 20 components
pca_20 = PCA(n_components=20)
pipeline_pca_20 = Pipeline(steps=[("scaler", scaler), ("pca_20", pca_20), ("clf", clf)])
pipeline_pca_20.fit(X_train, np.ravel(y_train))


# In[10]:


# Display accuracy of the classifier using the 20 principal components
pipeline_pca_20.score(X_test, y_test)


# In[11]:


# Visualize the covariance matrix using a heatmap
fig, ax = plt.subplots(1)
p = plt.imshow(pca_20.get_covariance(), cmap="viridis")
fig.colorbar(p, ax=ax)
plt.show()


# In[12]:


# Display covariance matrix
np.round(pd.DataFrame(pca_20.get_covariance()), 4)


# In[13]:


# Display the original image for an instance
image_original = X_train.iloc[4, :].to_numpy()
image_original = image_original.reshape([28, 28])
plt.imshow(image_original, cmap=plt.cm.gray_r)


# In[14]:


# Display the transformed image of the same instance
digits_pca_reduced = pca_20.fit_transform(X_train)
digits_pca_recovered = pca_20.inverse_transform(digits_pca_reduced)
image_pca = digits_pca_recovered[4, :].reshape([28, 28])
plt.imshow(image_pca, cmap=plt.cm.gray_r)


# In[15]:


# Display the principal components
pd.DataFrame(np.round(pca_20.components_, 4))


# In[16]:


# Display the amount of variance explained by the principal components
np.round(pca_20.explained_variance_, 4)


# In[17]:


# Display the percentage variance explained by the principal components
np.round(pca_20.explained_variance_ratio_, 4)

