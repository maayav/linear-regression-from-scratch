from sklearn.linear_model import LinearRegression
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

def gradientDescent(X,y,theta,iterations,LearningRate):
    cost = np.zeros(iterations) #basically our error rate
    for i in range(iterations):
        theta=theta - (LearningRate/len(X)) * np.sum(X * (X @ theta.T - y),axis=0)
        cost[i] = computeCost(X,y,theta)

    return theta,cost

#running the gradient descent and cost function
g,cost = gradientDescent(X,y,theta,iterations,LearningRate)
print(g)

finalcost=computeCost(X,y,g)
print(finalcost)




fig,ax = plt.subplots()
ax.plot(np.arange(iterations),cost,'r')
ax.set_xlabel('Iterations')
ax.set_ylabel('Cost')
ax.set_title('Error vs Training Epoch')
plt.savefig('images/error_vs_epoch.png', dpi=300, bbox_inches='tight')
plt.show() #you can either save it as a image file , or install a GUI backend for this to work 

#--scikit-learn comparision -- 
model = LinearRegression()
model.fit(X[:,1:],y) #dropping out base 1's columns cause sklearn has its own intercept

sk_theta=np.hstack([model.intercept_.reshape(1,1),model.coef_]) #shaping sklearn theta shape to match ours

print("my theta:    ",g)
print("sklearn theta:",sk_theta)
print("my cost: ",computeCost(X,y,g))
print("sklearn cost: ",computeCost(X,y,sk_theta))

