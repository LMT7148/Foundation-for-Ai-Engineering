#%%
import numpy as np
# Logistic Regression for binary classification 
class LogisticRegression:
    def __init__(self,num_fea,lr = 0.01):
        self.weights = np.random.rand(num_fea)
        self.bias = 0.0
        self.lr = lr 
    def forward(self,X):
        z = X @ self.weights + self.bias # (N, num_fea) @ (num_fea,) 
        z = np.clip(z, -500, 500)
        a = 1/(1+np.exp(-z))  #(N,)
        return a
    def compute_loss(self,p,y):
        y = np.asarray(y) # convert y into numpy array, (N,K)
        eps = 1e-15
        p = np.clip(p,eps,1-eps) # make sure eps < p < 1 - eps so log(p) won't reach inf or 0,(N,K)
        return -1/y.shape[0] * (np.sum(y*np.log(p)))
    def predict(self,X,threshold):
        p = self.forward(X) #(N,K)
        y = np.argmax(p,axis = 1)
        loss = self.compute_loss(p,y)
        print(f"loss : {loss}")
        return y + 1
    def fit(self,X,y,epochs = 10000):
        y = np.asarray(y) # convert y into numpy array, (N,K), one-hot encoded 
        
        N = X.shape[0]
        for epoch in range(epochs):
            p = self.forward(X) # (N,K)
            
            dW = (1/N) * (X.T @ (p - y))
            db = (1/N) * np.sum(p - y)

            self.weights = self.weights - self.lr * dW
            self.bias = self.bias - self.lr * db

            if(epoch % 100 == 0):
                loss = (np.sum(self.compute_loss(p,y)))/N
                print(f"loss at epoch {epoch} : {loss}")

#Testing
np.random.seed(42)
N_per_class = 100
X0 = np.random.randn(N_per_class, 10) + np.array([2]*10) # many points around [2] * 10
X1 = np.random.randn(N_per_class, 10) + np.array([6]*10) # many points around [6] * 10
X = np.vstack([X0,X1])
y = np.array([0] * N_per_class + [1] * N_per_class)
idx = np.random.permutation(len(X))
X,y = X[idx],y[idx]

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(X,y,random_state= 42,test_size=0.2)
model = LogisticRegression(10)
model.fit(X_train,y_train)
y_pred = model.predict(X_test,0.5)
# %%
# Multi class version
def softmax(X):
    #input (N,K)
    X = np.asarray(X)
    exp_X = np.exp(X-np.max(X,axis = 1,keepdims= True)) # prevent overflow, shape (N,K)
    return exp_X / np.sum(exp_X, axis=-1, keepdims=True)

class LogisticRegression_multi_class:
    def __init__(self,num_fea,num_label,lr = 0.01):
        self.weights = np.random.rand(num_fea,num_label)
        self.bias = np.random.rand(num_label)
        self.lr = lr 
    def forward(self,X):
        z = X @ self.weights + self.bias # (N, num_fea) @ (num_fea,K) 
        return softmax(z) #(N,K)
    def compute_loss(self,p,y):
        y = np.asarray(y) # convert y into numpy array, (N,K)
        eps = 1e-15
        p = np.clip(p,eps,1-eps) # make sure eps < p < 1 - eps so log(p) won't reach inf or 0,(N,K)
        return -1/y.shape[0] * (np.sum(y*np.log(p)))
    def predict(self,X):
        p = self.forward(X) #(N,K)
        y = np.argmax(p,axis = 1)
        return y
    def fit(self,X,y,epochs = 10000):
        y = np.asarray(y) # convert y into numpy array
        N = X.shape[0]
        for epoch in range(epochs):
            p = self.forward(X) # (N,K)
            
            dW = (1/N) * (X.T @ (p - y))
            db = (1/N) * np.sum(p - y,axis = 0)

            self.weights = self.weights - self.lr * dW
            self.bias = self.bias - self.lr * db

            if(epoch % 100 == 0):
                loss = (self.compute_loss(p,y))
                print(f"loss at epoch {epoch} : {loss}")
#in practice,just import it through sklearn
from sklearn.linear_model import LogisticRegression
#...