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
from sklearn.neural_network import MLPClassifier

import warnings
warnings.simplefilter("ignore")


# In[2]:


# Load a subset with 1000 instances of the MNIST digits dataset
#trains = pd.read_csv("AustraliaTrain.csv")
#trains = pd.read_csv("AustraliaTrain_pp.csv")
trains = pd.read_csv("AustraliaTrain_pp2.csv")
trains.dropna(axis=0)
X = trains[
    [
#     Full feature selection ====>
#        "Sydney","Melbourn","Brisbane","Perth", "female","less31","above60","lowinc","highinc","edubach","edugrad","license","owner","reqcar",
#        "adultkid","multiple","Ampeak","Pmpeak","shopping","social","info","busto","driveto","cycleto","dropedto",
#        "crowded","overcrow","activity","walkfrom","bikefrom","pickedfr","parttime","selfemp","outwork","peakfare","students","seniorco","costdol","intrmins","wtmins",
#        "acctmins","ttmins","unknown","railsig","railmodr","costneg","wtneg"
#     Good feature selection ====>       
          "peakfare","adultkid","seniorco","less31","intrmins","costdol","costneg","wtneg","wtmins"
    ]
]
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)


# In[3]:


# Subset input and output features
y = trains[["prSat"]]


# In[4]:


# Split the data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=1234
)

mlpModel = MLPClassifier(random_state=123)
mlpModel.fit(X_train, y_train)
print(mlpModel.score(X_test, y_test))

