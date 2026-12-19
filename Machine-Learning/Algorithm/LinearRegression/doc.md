# Linear Regression

**Problem:** We need to train a model that can predict a continuous output $y$ given input features $x$ (where $x$ is a vector).

We assume a linear relationship:

$$
y = w \cdot x + b
$$

- $w$: weight (slope)
- $b$: bias (intercept)

For multiple features:

$$
y = W^T \cdot x + b
$$

where:
- $W = [w_1, w_2, \dots, w_n]^T$ (weight vector)
- $b$ is a scalar (a single number)

In short, it is the dot product of $W$ and $x$, plus the bias. We need to find the values of $W$ and $b$ so that the model can predict as **accurately** as possible ($y_{pred} \approx y$).

---

## Loss Function

To measure how accurate the model is, we use a **loss function**. For this algorithm, it is the **Mean Squared Error (MSE)**:

$$
MSE = \frac{1}{N} \sum_{i=1}^{N} (y_i - y_{pred, i})^2
$$

**Squaring the error** penalizes large errors more heavily than small ones. Furthermore, it is differentiable, which makes optimization much easier.

---

## Optimization: Gradient Descent (Method 1)

To minimize the loss function, we use **Gradient Descent**:

note : you can learn gradient descent by yourself :3

1. Initialize $w$ and $b$ randomly.
2. Compute the prediction: $y_{pred} = W^T x + b$.
3. Compute the loss (MSE).
4. Compute the gradients:

$$
\frac{\partial L}{\partial w_i} = \frac{2}{N} \sum_{j=1}^{N} (y_{pred, j} - y_j) \cdot x_{j, i}
$$

$$
\frac{\partial L}{\partial b} = \frac{2}{N} \sum_{j=1}^{N} (y_{pred, j} - y_j)
$$

5. Update $w$ and $b$:

$$
w_i = w_i - lr \cdot \frac{\partial L}{\partial w_i}
$$

$$
b = b - lr \cdot \frac{\partial L}{\partial b}
$$

*(where $lr$ is the learning rate)*

The number of updates to the weights and bias depends on the number of **epochs** we choose. *(Tip: Feature scaling is recommended for faster convergence).*

### Vectorized Gradient Descent (Matrix Form)

Instead of updating each weight $w_i$ one by one with a loop, we can compute all predictions and gradients at once using matrix operations. This is much faster and matches how we implement it in code (e.g., NumPy):

Let:
- $X \in \mathbb{R}^{N \times d}$ be the feature matrix ($N$ samples, $d$ features)
- $W \in \mathbb{R}^{d}$ be the weight vector
- $y, y_{pred} \in \mathbb{R}^{N}$ be the true and predicted target vectors

1. Compute all predictions:

$$
y_{pred} = XW + b
$$

2. Compute the gradients in matrix form:

$$
\frac{\partial L}{\partial W} = \frac{2}{N} X^T (y_{pred} - y)
$$

$$
\frac{\partial L}{\partial b} = \frac{2}{N} \sum_{j=1}^{N} (y_{pred, j} - y_j)
$$

3. Update $W$ and $b$:

$$
W = W - lr \cdot \frac{\partial L}{\partial W}
$$

$$
b = b - lr \cdot \frac{\partial L}{\partial b}
$$


---

## Fun Facts

### 1. Closed-form Solution (Method 2)
The MSE loss function in Linear Regression is **convex** (it has only one global minimum and no local minima or maxima). Therefore, we can set the gradient of the whole function to zero and solve for the minimum point directly. After some linear algebra, we get the **Normal Equation**:

$$
W = (X^T X)^{-1} X^T y
$$

> **Note:** $X$ includes a column of `1`s to account for the bias term. This method is not suitable for very large datasets due to the high computational cost of inverting the matrix.

### 2. Polynomial Regression
We can make a Linear Regression model capture "non-linear" relationships by transforming the input features into non-linear ones (e.g., squaring or multiplying them together):

$$
y = w_1 x_1^2 + w_2 x_2^2 + w_3 x_1 x_2 + \dots + b
$$

### 3. Connection to Deep Learning
Linear Regression is simply a **single neuron** (or a single-layer neural network) without an activation function. We can also add **L2 Regularization (Ridge)** or **L1 Regularization (Lasso)** to prevent overfitting.
