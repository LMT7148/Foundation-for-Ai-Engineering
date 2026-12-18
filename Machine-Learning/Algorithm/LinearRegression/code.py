#%%
import numpy as np

#Some random data 
np.random.seed(7148)
X = np.random.rand(100,10) # 100 data points with 10 features each

W_true,b_true = np.random.rand(10),np.random.rand()

y = ((X @ W_true) + b_true).squeeze()

#%%  MSE loss func
def MSE(y_pred ,y,N):
    return np.sum( (y_pred - y)**2 ) / N 
#Method 1 : Gradient descent
epochs = 10000
lr = 0.1
W,b = np.random.rand(10),np.random.rand()
N = X.shape[0]


for epoch in range(epochs):
    y_pred = ((X @ W) + b)
    loss = MSE(y_pred,y,N)
    #update weight from 1 to N
    dW = 2/N*(X.T @ (y_pred-y)) 
    W = W - lr*dW
    #upd bias
    db = 2/N*np.sum(y_pred - y)
    b = b - lr*db


# %% Method 2 : use formula , sklearn :)
import sklearn
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X,y)
# model.predict(...)