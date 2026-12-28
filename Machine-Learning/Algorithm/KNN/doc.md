# K-Nearest Neighbors (KNN)

One of the simplest and most intuitive algorithms in machine learning.

## 1. Core Concept

KNN is a **lazy learning** (instance-based), **non-parametric** algorithm:
- **No explicit training or optimization:** It simply stores the entire training dataset in memory.
- **Prediction:** Given a new data point, KNN finds the $K$ closest points in the training set and predicts:
  - **Classification:** Majority vote (or weighted vote).
  - **Regression:** Average (or weighted average).

> **Mental model:** Treat each training sample as a point in an $N$-dimensional space, where $N$ is the number of features, and memorize all points.

---

## 2. Distance Metrics

Distance metrics define how we measure "closeness" between two points $a$ and $b$.

| Metric | Formula | Best Used For |
| :--- | :--- | :--- |
| **Euclidean (L2)** | $d(a, b) = \sqrt{\sum (a_i - b_i)^2}$ | Numerical, tabular data (default choice) |
| **Manhattan (L1)** | $d(a, b) = \sum \lvert a_i - b_i \rvert$ | Numerical data with many **outliers** (less sensitive than L2) |
| **Cosine Distance** | $d(a, b) = 1 - \frac{a \cdot b}{\lVert a \rVert \lVert b \rVert}$ | High-dimensional data & **NLP / text embeddings** |

> **Always apply Feature Scaling** (e.g., `StandardScaler`, `MinMaxScaler`) before using KNN. Without scaling, features with larger magnitudes will dominate the distance calculation.

### Notes on High-Dimensional Data
- **Why Cosine for text embeddings?** We care about the **angle** (direction/semantic similarity) between vectors rather than their magnitude.
- **Curse of Dimensionality:** As dimensions increase, Euclidean distance becomes less meaningful (all points start appearing equally far apart). If you must use KNN on high-dimensional data, apply **dimensionality reduction** (e.g., PCA) first.

---

## 3. Choosing $K$

$K$ is a hyperparameter that controls the **bias–variance tradeoff**:

- **$K = 1$:** Prediction depends solely on the single nearest point. Very sensitive to noise → **High variance (Overfitting)**.
- **Small $K$ (e.g., 3–5):** Captures complex decision boundaries well while staying more stable than $K = 1$.
- **Large $K$:** Produces smoother decision boundaries and is more robust to noise, but includes points that may be too far away → **High bias (Underfitting)**.

**Practical tips:**
- A common rule of thumb is $K \approx \sqrt{N}$ (where $N$ is the number of training points).
- In practice, tune $K$ using **Cross-Validation** rather than relying solely on the heuristic.
- For binary classification, pick an **odd $K$** to avoid ties.

---

## 4. Weighted KNN

To reduce sensitivity to the choice of $K$, we can weight each neighbor inversely by its distance. A neighbor at distance `0.1` should matter far more than one at distance `5.0`:

$$w_i = \frac{1}{d_i + \epsilon}$$

*(where $\epsilon$ is a tiny positive constant to prevent division by zero).*

- **Regression (weighted average):**
  $$\hat{y} = \frac{\sum_{i=1}^{K} w_i y_i}{\sum_{i=1}^{K} w_i}$$
- **Classification (weighted vote):** Sum the weights for each class and pick the class with the largest total weight.

---

## 5. Pros, Cons & Complexity

| Aspect | Brute-Force KNN |
| :--- | :--- |
| **Training time** | $O(1)$ |
| **Prediction time** | $O(N \cdot d)$ per query |
| **Memory** | $O(N \cdot d)$ |

- **Pros:** Simple to implement, no training phase, naturally handles multi-class problems and non-linear boundaries.
- **Cons:** Slow inference on large datasets, memory-heavy, sensitive to feature scales, irrelevant features, and imbalanced classes.

---

## 6. Speeding Up KNN (Space Partitioning)

Because brute-force KNN computes the distance from a query point to *every* training point, it is slow for large datasets. Spatial data structures help prune unnecessary comparisons.

### KD-Tree (K-Dimensional Tree)

Stores training points in a binary tree to speed up nearest-neighbor search in low-to-moderate dimensions.

#### Building the Tree
1. Start at the root node containing all training points.
2. Pick a splitting dimension:
   - **Cyclically:** `dim = depth % N`
   - **Widest spread:** Choose the dimension with the largest `max - min` among points in the current node.
3. Compute the **median** value along that dimension (median keeps the tree balanced; mean can skew it with outliers).
4. Split the points into left (`< median`) and right (`>= median`) child nodes.
5. Repeat recursively until a node contains `<= leaf_size` points, then turn it into a **leaf node**.

> Internal nodes store only the split dimension and split value. Actual data points live in the leaf nodes.

#### Querying (Prediction)
1. **Traverse down:** Starting from the root, compare the query point's coordinate against each node's split value until reaching a leaf node.
2. **Initialize heap:** Maintain a **max-heap** of size $K$ storing the closest points found so far (ordered so the **largest** distance is at the top). Fill remaining slots with `∞` if the leaf has fewer than $K$ points. Let $R$ be the **maximum** distance currently in the heap (the $K$-th nearest neighbor distance).
3. **Backtrack & prune:** Move back up to the parent node and compute the perpendicular distance from the query point to the splitting hyperplane (`|query[dim] - split_val|`):
   - **If `dist_to_split >= R`:** The other branch cannot possibly contain a closer point than our $K$-th best → **skip (prune)** that entire subtree.
   - **If `dist_to_split < R`:** A closer point might exist on the other side → explore that branch, updating the heap and $R$ whenever a closer point is found.
4. Repeat backtracking until returning to the root node.

### Other Alternatives
- **Ball Tree:** Similar concept, but partitions points into nested **hyperspheres** instead of axis-aligned boxes. Performs better than KD-Tree in moderate-to-higher dimensions.
- **ANN (Approximate Nearest Neighbors):** Both KD-Tree and Ball Tree degrade in very high dimensions ($d > 20$). Modern production systems (e.g., RAG/embedding search) use algorithms like **HNSW** or **IVF** (via libraries like FAISS or Annoy).