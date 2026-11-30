import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

my_data = pd.read_csv('home.txt',names=["size","bedroom","price"]) #read the data

#normalize the features using normalizaiton
my_data=(my_data - my_data.mean())/my_data.std()

#matrices
X = my_data.iloc[:,0:2]
ones=np.ones([X.shape[0],1])    #line 12,13 creates a column full of 1 to the left side of the table
X=np.concatenate((ones,X),axis=1)    #1's lets the computer figure out the "base starting price"

y=my_data.iloc[:,2:3].values # Grab all rows (:) and only the 3rd column (index 2) as our "answer key", then con

#Blank guess dials
theta=np.zeros([1,3])

#setting hyperparameters
LearningRate=0.01
iterations=1000

#Compute Cost functions Error Formula
def computeCost(X,y,theta):
    tobesummed=np.power(((X @ theta.T)-y),2)
    return np.sum(tobesummed)/(2 * len(X))

print(computeCost(X,y,theta))