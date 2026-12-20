# Decision Tree

No more gradient descent! We'll talk about a model that predicts the outcome through yes/no questions.

> **Note:** In this part, we only talk about a single Decision Tree. No Gradient Boosting, Random Forest, etc. — just not now.

---

## 1. General Overview

Given tabular data with a bunch of numerical and categorical features, a Decision Tree will ask multiple questions like `if x > 0.5` or `if y == True` at each depth, and after several depths, it will give us the output. Basically, it builds an `if/else` tree that is deep enough to predict accurately.

**How is that tree built?**
At each node, the model chooses the best feature (and threshold) to split the data into 2 nodes (we will decide when it stops splitting). The best feature is chosen based on a **split criterion**: measuring which feature makes the child nodes as pure (uniform) as possible.

---

## 2. Split Criteria

### 2.1. For Classification Problems

#### Gini Impurity
Measures the probability that a randomly chosen sample would be misclassified if it were labeled according to the class distribution at that node.

Think about it this way: Given a node with many samples and some labels, you pick a sample, remember its label, then put it back. Pick another sample and compare its label with the first one. Gini impurity tells you the probability that they have 2 different labels.

If many samples in that node have the same label, Gini impurity will reach $0$. That's how it measures the impurity of a node: the lower the Gini impurity gets, the more uniform the samples are.

From the explanation, we get:

$$\text{Gini}(S) = 1 - \sum_{k} p_k^2$$

where $p_k$ is the proportion of class $k$ in $S$.

#### Entropy
Just like Gini impurity, Entropy measures the disorder in a node. $-\log_2(p)$ is the "surprise" value of $p$ (how rarely it shows up). Multiply it by $p$ to decide how much that class affects the entire node (like weights):

$$\text{Entropy}(S) = - \sum_{k} p_k \log_2(p_k)$$

Same as Gini, lower is better.

#### Information Gain (IG)
The reduction of impurity (Gini or Entropy) after a split, used to decide which feature we should choose:

$$\text{IG}(S, \text{feature}, \text{threshold}) = \text{Impurity}(S) - w_{\text{left}} \cdot \text{Impurity}(S_{\text{left}}) - w_{\text{right}} \cdot \text{Impurity}(S_{\text{right}})$$

Our mission is to choose the feature and threshold that maximize $\text{IG}$.

**Notes:**
* $w_{\text{left}}$ and $w_{\text{right}}$ (weights) are the proportions of samples in each child node when we split $S$ into $S_{\text{left}}$ and $S_{\text{right}}$ (i.e., $w_{\text{left}} = \frac{|S_{\text{left}}|}{|S|}$ and $w_{\text{right}} = \frac{|S_{\text{right}}|}{|S|}$).
* **Threshold** is how we split the data with a given feature. The previous formula is just an example; in practice, we can split 1 node into many nodes (based on which version of the decision tree we use).
* There is no rigid way that tells us how to split a node. It is diverse and depends on the type of features we are working with, the version of the decision tree, etc.

### 2.2. For Regression Problems
We simply replace Gini (or Entropy) with MSE (or MAE) and compute **Variance Reduction** (or MAD if we use MAE). For the leaf, it will take the mean value as the predicted output.

---

## 3. Numerical and Categorical Feature Splitting

### 3.1. Numerical Features
Most models will split a node with numerical features (if chosen) into 2 child nodes (binary splitting).

**Exact and local greedy search:** Take candidate thresholds and pick the best one.
* **Adjacent Midpoint (1):** Pick a feature, sort all the values of that feature from the samples in the node, take every midpoint $\frac{v_i + v_{i+1}}{2}$ sequentially, compute $\text{IG}$, and choose the midpoint that gives the largest $\text{IG}$ (standard method for CART). *(Note: skip if $v_i = v_{i+1}$.)*
* **Observed-Value Endpoints (2):** No more midpoints; take each $v_i$ as a threshold and pick the best option.

> **Optimization:** After some voodoo stuff, it's proven that splitting between $v_i$ and $v_{i+1}$ won't give us an optimal split if $\text{class}(v_i) = \text{class}(v_{i+1})$. So we only keep candidate thresholds $x$ where $v_i < x < v_{i+1}$ (2 nearest data values) and $\text{class}(v_i) \neq \text{class}(v_{i+1})$.

*(Note: There are even more ways to split numerical features, but for a single decision tree, this is enough.)*

### 3.2. Categorical Features

#### Multiway Splits
Simply put each value of the feature corresponds to one node, but it doesn't work well on high-cardinality features (zip code, ID, etc.).

#### Binary Subset Splits
Fun fact: most modern models based on decision trees exclusively build binary trees, hence this method.
* Partitioning $K$ values into 2 sets: $S$ and $\neg S$ (`not_S`). If $x \in S$, go left; otherwise, go right.
* The number of ways we can create subsets is $2^{K-1} - 1$ (or $2^{K-1} - 2$ excluding trivial splits, which is fine for small $K$, but a nightmare for large $K$).

**Solution if $K$ is large:**
* **a. For regression or binary (1 or 0) classification problems:**
  We sort the values of that feature according to the average target value of the rows in each category (for regression) or the proportion of class $1$ for the rows in each category:
  $$\frac{\text{count}(\text{rows with } y=1 \text{ in category})}{\text{count}(\text{rows in category})}$$
  After sorting, we just need to test $K - 1$ adjacent cuts (subsets must be adjacent on that sorted list for some voodoo reason).

* **b. For classification problems with more than 2 classes:**
  * If $K \le 10$: Just brute-force check for the best option.
  * If $K > 10$: In practice, we mostly preprocess the data using techniques like One-Hot Encoding, Ordinal Encoding, etc. *(We will learn about preprocessing later.)*

---

## 4. Preventing Overfitting

One drawback of Decision Trees is that they easily overfit if we don't stop splitting nodes. Generally, there are many ways we can stop this by pruning the decision tree:

* **Pre-pruning:** Stops the tree before it fully grows.
  * Hyperparameters: `max_depth`, `min_samples_leaf`, `min_information_gain`, `max_leaf_nodes`, etc.
* **Post-pruning:** Trims the tree after it has fully grown.
  * *Cost-complexity pruning:* Adds a penalty proportional to the number of leaves. Increase the penalty to get smaller trees.It minimizes the penalized error score:

  $$R_\alpha(T) = R(T) + \alpha |T|$$
    - $R(T)$: Total training error/impurity across the leaves of tree $T$ (e.g., misclassification rate, Gini impurity, or RSS/MSE).
    - $|T|$: Number of leaf (terminal) nodes in the tree.
    - $\alpha \ge 0$: Complexity (regularization) hyperparameter controlling the penalty per leaf.
    
    To decide whether to collapse an internal node $t$ (and its subtree $T_t$) into a single leaf, use the **effective cost** ($\alpha_{\text{eff}}$):
    $$\alpha_{\text{eff}}(t) = \frac{R(t) - R(T_t)}{|T_t| - 1}$$
  
  * *Reduced error pruning:* Removes a subtree if the validation error does not increase.

---

## 5. General Models Based on Decision Trees

### 5.1. ID3
One of the simplest Decision Tree models. It combines Entropy + $\text{IG}$, uses multiway splits, and only accepts categorical features. When splitting nodes, it evaluates features sequentially, computes $\text{IG}$, takes the best option, and so on.
* **Drawback:** Standard ID3 can only deal with classification problems and is prone to overfitting due to having no pruning.

### 5.2. C4.5 and Gain Ratio
A better version of ID3. It can deal with numerical features (choosing thresholds through midpoints) and prevents bias from Information Gain.

> **Fun fact:** Information Gain is usually biased toward categorical features with many values.

C4.5 doesn't choose the best feature to split using Information Gain; it uses **Gain Ratio**:

$$\text{GainRatio} = \frac{\text{IG}}{\text{SplitInfo}}$$

where:

$$\text{SplitInfo}(S) = - \sum_{v} \frac{|S_v|}{|S|} \log_2\left(\frac{|S_v|}{|S|}\right)$$

$\text{SplitInfo}$ penalizes categorical features that have many unique values.

### 5.3. CART (Classification and Regression Tree)
An even better model. It can split nodes using both numerical and categorical features (strictly binary splits) and can deal with both regression and classification problems.