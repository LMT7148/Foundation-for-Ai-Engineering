# Logistic Regression (From Scratch)

After working with **Linear Regression** for regression problems, today we'll talk about **Logistic Regression** for **classification problems**—even though its name contains "Regression" :?

---

## 1. Logistic Regression (Binary Version)

This model works best for **binary classification** (at least at this point). Generally, it is just Linear Regression, except that after computing the linear combination from $x$, $w$, and $b$, we pass it through the **sigmoid** function to predict the final output.

### Facts about the Sigmoid Function
$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

- Mathematically, its value ranges from $0$ to $1$.
- Logistic Regression interprets this output as a **probability** to make a prediction (e.g., if $\sigma(z) > 0.5$, predict $1$; otherwise predict $0$).
- Unlike Linear Regression, Logistic Regression is less distorted by extreme outliers (especially those lying on the correct side of the decision boundary).

### Step-by-Step Pipeline
Given `X.shape = (N, num_fea)` and `W.shape = (num_fea,)`:

```text
Features X -> Z = X @ W + b -> p = sigmoid(Z) -> y_pred (1 if p > 0.5 else 0)
```

> **Note:** For each data point (from $1$ to $N$), Logistic Regression produces one probability $p$, which is then mapped to a predicted class `y_pred`.

---

## 2. Loss Function & Gradient Descent

Because combining **MSE** with the **sigmoid** function creates a **non-convex** loss surface (bad for optimization), we can't use MSE to optimize weights and bias like we did in Linear Regression. Instead, we use **Binary Cross-Entropy Loss** (also known as **Log Loss**).

For a single data point $i$:
$$L_i = -\left(y_i \log(p_i) + (1 - y_i) \log(1 - p_i)\right)$$

For the entire dataset ($N$ data points):
$$L = -\frac{1}{N} \sum_{i=1}^{N} \left(y_i \log(p_i) + (1 - y_i) \log(1 - p_i)\right)$$

### Derivation via Chain Rule (1 Data Point)
Let's apply gradient descent on 1 data point first (since it's easier), then generalize to the entire batch.

Let $a(z) = \sigma(z) = p$. Using the chain rule:
$$\frac{dL}{dw} = \frac{dL}{da} \cdot \frac{da}{dz} \cdot \frac{dz}{dw}$$

We have:
- $\frac{dL}{da} = -\left(\frac{y}{p} - \frac{1 - y}{1 - p}\right)$
- $\frac{da}{dz} = a(z)(1 - a(z)) = p(1 - p)$ *(the beauty of sigmoid -.-)*
- $\frac{dz}{dw} = x$

Multiplying them together, the $p(1 - p)$ terms cancel out nicely:
$$\frac{dL}{dw} = (p - y)x$$

To compute the gradients for all weights at the same time, we use the dot product: `X.T @ (p - y)` instead of simple multiplication  
*(where `X.shape = (1, num_fea)` and `p.shape = y.shape = (1,)`).*

### Vectorization (Entire Batch)
With many data points, we have `X.shape = (N, num_fea)` and `p.shape = y.shape = (N,)`:

$$\frac{dL}{dW} = \frac{1}{N} X^T (p - y)$$

$$\frac{dL}{db} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)$$

*(Note: This still computes the gradient for each data point separately and then takes the mean.)*

In NumPy:
```python
dW = (1 / N) * (X.T @ (p - y))
db = (1 / N) * np.sum(p - y)
```

### Parameter Update
Just like Linear Regression:
```python
W = W - lr * dW
b = b - lr * db
```

---

## 3. Logistic Regression (Multiclass Version)

For multiclass classification problems ($K$ classes), we use the **Softmax** function instead of Sigmoid.

> **Fun fact:** Sigmoid is just a special case of Softmax with 2 labels (assigned values $0$ and $1$).

With $K$ labels:
$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

Softmax takes a vector of shape `(1, K)` and outputs a vector of shape `(1, K)` representing the probability distribution across all $K$ classes.

### Matrix Shapes & Forward Pass
In this version, each label has its own set of weights and bias:
- `X.shape = (N, num_fea)`
- `W.shape = (num_fea, K)`
- `b.shape = (1, K)`

Forward pass:
```text
Z = X @ W + b        # shape: (N, K)
P = softmax(Z)       # shape: (N, K)
Y                    # shape: (N, K), one-hot encoded (1 in one column, 0 elsewhere)
```

### Loss Function & Optimization
We use **Categorical Cross-Entropy Loss**:
$$L = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{K} y_{ij} \log(p_{ij})$$

it's complex...But still, DL / DW = (P-Y) ( prove it yourself .-. )

Gradient computation:
```python
dZ = P - Y                                        # shape: (N, K)
dW = (1 / N) * (X.T @ dZ)                         # shape: (num_fea, K)
db = (1 / N) * np.sum(dZ, axis=0, keepdims=True)  # shape: (1, K)
```

*(Notice the difference? We compute with matrices now!)*

---

> **Fun fact:** Just like Linear Regression, Logistic Regression is a simple version of a **Neural Network**—except this time, it has a non-linear **activation function** (Sigmoid or Softmax).