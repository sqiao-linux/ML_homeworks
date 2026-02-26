#!/usr/bin/env python
# coding: utf-8

# In[2]:


# Import packages and functions
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet

# Load the world happiness dataset
happiness = pd.read_csv("world_happiness_2017.csv")

# Define input and output features
X = happiness[["trust_government_corruption", "generosity"]]
y = happiness[["happiness_score"]]

# Scale the input features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Initialize an elastic net regression model
modelENet = ElasticNet()

# Fit the model 
modelENet.fit(X,y)

# Print estimated intercept weight
print(modelENet.intercept_)

# Print estimated weights for input features
print(modelENet.coef_)

# Predict and print the happiness score for a country with standardized
# trust_government_corruption=-0.01 and health_life_expectancy=0.73
print(modelENet.predict([[-0.01, 0.73]]))


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




