#%%
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from Algorithm.DecisionTree.C45 import *
# Dataset id : look up on internet
#   19  = Car Evaluation (4 nhãn, mất cân bằng - mặc định)
#   101 = Tic-Tac-Toe Endgame (2 nhãn, dễ thấy overfitting)
#   105 = Congressional Voting Records (2 nhãn, có dữ liệu thiếu)
DATASET_ID = 27
# 1. dataset downloading
dataset = fetch_ucirepo(id=DATASET_ID)
print("Dataset:", dataset.metadata.name)

X = dataset.data.features.copy()
y = dataset.data.targets.iloc[:,0]  # ép DataFrame -> Series

# Deal with nan value
num_cols = X.select_dtypes(include = [np.number]).columns
cat_cols = X.select_dtypes(include=['object', 'category', 'string']).columns

X[num_cols] = X[num_cols].fillna(X[num_cols].median())
X[cat_cols] = X[cat_cols].fillna("missing")


# train_test_split , stratify = y ensures that the proportion of classes in y remains the same in both training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)



#%%
# Predict with ID3

model = C4_5(
    max_depth=5,
    min_information_gain=1e-4,
    min_sample_leaf= 1,
    max_leaf_nodes=None,
)
model.fit(X_train, y_train)


y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)



#predict with other Decision Tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)


X_train_enc = preprocessor.fit_transform(X_train)
X_test_enc = preprocessor.transform(X_test)

model0 = DecisionTreeClassifier(criterion="gini", random_state=42)
model0.fit(X_train_enc, y_train)
y_pred_train0 = model0.predict(X_train_enc)
y_pred_test0 = model0.predict(X_test_enc)

train_acc0 = accuracy_score(y_train, y_pred_train0)
test_acc0 = accuracy_score(y_test, y_pred_test0)

train_acc = accuracy_score(y_train, y_pred_train)
test_acc = accuracy_score(y_test, y_pred_test)



print()
print(f"Train Accuracy:    {train_acc*100:.4f} %")
print(f"Test  Accuracy:    {test_acc*100:.4f} %")
print(f"---------------------------")
print(f"Train Accuracy with other model:    {train_acc0*100:.4f} %")
print(f"Test  Accuracy with other model:    {test_acc0*100:.4f} %")
print("cat_cols:", model.cat_cols)
print("root split_att:", model.root.split_att)




# %%