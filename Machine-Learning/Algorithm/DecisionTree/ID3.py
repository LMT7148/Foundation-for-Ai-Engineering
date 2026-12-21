#%%
import numpy as np
import pandas as pd
#ID3

#Compute entropy, given frequency of targets ;
def Entropy_calc(freq):
    freq = freq[freq != 0]
    prob = freq / np.sum(freq)
    return -np.sum(prob* np.log2(prob))


#Initiate Node
class Node:
    def __init__(self,entropy = 0,idx = None , children = None,depth = 0):
        self.idx = idx  
        self.children = children
        self.entropy = entropy
        self.split_att = None
        self.label = None
        self.depth = depth
        self.order = None # order of values of split_attributes correspond to children_node

#Decision Tree
class ID3:
    def __init__(self,max_depth = 10,min_information_gain = 1e-4,min_sample_leaf = 1,max_leaf_nodes = None):
        self.max_depth = max_depth # if tree reach this depth,stop splitting
        self.min_information_gain = min_information_gain # if the IG value after reach < this value, don't split
        self.min_sample_leaf = min_sample_leaf # if the children node have samples < this value, don't split
        self.max_leaf_nodes  = max_leaf_nodes # stop splitting if tree has this value of leaf_nodes

    def fit(self,data,target):
        self.data = data
        if isinstance(target, pd.DataFrame):
            target = target.iloc[:, 0] # turn back to Series
        self.target = target
        
        self.data = data.reset_index(drop=True)
        self.target = target.reset_index(drop=True)
        
        self.idx = list(range(len(data)))
        self.attributes = data.columns.tolist()
        # Start from the root
        self.root = Node(entropy = self.Node_entropy(self.idx), idx = self.idx,)
        queue = [self.root]
        self.leaves = len(queue)
        while queue:
            curr_node = queue.pop()
            #Decide splitting or not
            if(curr_node.depth < self.max_depth):
                self.split(curr_node)
                if(not curr_node.children):
                    curr_node.label = self.Node_label(curr_node.idx)
                else:
                    self.leaves -= 1 # this node is no longer leave node
                    queue += curr_node.children
            else:
                curr_node.label = self.Node_label(curr_node.idx)

    def Node_label(self,idx):
        label = self.target.iloc[idx].mode()[0]
        return label    
    def Node_entropy(self,idx):
        freq = self.target.iloc[idx].value_counts()
        return Entropy_calc(freq)
    def split(self,node):
        idx = node.idx
        best_split = []
        best_att = None
        best_gain = 0
        sub_data = self.data.iloc[idx,:]
        #Choosing features for splitting
        temp = 0
        for att in self.attributes:
            value = sub_data.loc[:,att].unique().tolist()
            splits = []
            for val in value:
                ids = sub_data[sub_data[att] == val].index.tolist()
                splits.append([i for i in ids])
            Sum = 0 
            for split in splits :

                #each split contains a list of idx just like a node
                entropy = self.Node_entropy(split)
                prob = len(split) / len(idx)
                Sum += entropy * prob
            IG = node.entropy - Sum
            if(IG < self.min_information_gain or any(len(s) < self.min_sample_leaf for s in splits) ):
                continue
            if(self.max_leaf_nodes != None):
                if(self.leaves + len(splits) - temp - 1 > self.max_leaf_nodes):
                    continue
            if( IG > best_gain):
                self.leaves -= temp
                best_gain = IG
                best_att = att
                best_split = splits
                self.leaves += len(best_split)
                temp = len(best_split)
                node.order = value
        #splitting
        if best_att is None:
            node.label = self.Node_label(idx)
            return
        node.split_att = best_att
        children = []
        for split in best_split:
            arr = Node(idx = split, depth = node.depth + 1 , entropy = self.Node_entropy(split))
            children.append(arr)
        node.children = children
    def predict(self,X):
        idx = X.shape[0]
        res = [None]*idx
        for i in range(idx):
            data_point = X.iloc[i, :]
            node = self.root
            while node.children:
                cnt = 0
                matched = False
                att = node.split_att
                for children in node.children:
                    if(data_point[att] == node.order[cnt] ):
                        node = children
                        matched = True
                        break
                    cnt += 1
                if not matched:
                    res[i] = self.Node_label(node.idx)
                    break
            else: # do this if it end normally,not break
                res[i] = node.label
        return res

# %%
