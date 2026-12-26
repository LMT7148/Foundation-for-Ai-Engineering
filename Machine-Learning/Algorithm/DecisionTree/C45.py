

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
        self.order = None  # order of values of split_attributes correspond to children_node
        self.presorted_col = None # An array of lists of idx this node has and sort according to num_features, there are many num_fea so this is an matrix
        self.thres = None
        

#Decision Tree
class C4_5:
    def __init__(self,max_depth = 10,min_information_gain = 1e-4,min_sample_leaf = 1,max_leaf_nodes = None):
        self.max_depth = max_depth # if tree reach this depth,stop splitting
        self.min_information_gain = min_information_gain # if the IG value after reach < this value, don't split
        self.min_sample_leaf = min_sample_leaf # if the children node have samples < this value, don't split
        self.max_leaf_nodes  = max_leaf_nodes # stop splitting if tree has this value of leaf_nodes

    def fit(self,data,target):
        if isinstance(target, pd.DataFrame):
            target = target.iloc[:, 0] # turn back to Series
        self.data = data.reset_index(drop=True)
        self.target = target.reset_index(drop=True)
        self.num_order = {}

        self.cat_cols = data.select_dtypes(include =['category', 'object', 'string']).columns.tolist()
        self.num_cols = data.select_dtypes(include = [np.number]).columns.tolist()
        self.presorted_col = []
        i = 0
        for num_att in self.num_cols:
            self.num_order[num_att] = i
            arr = self.data.sort_values(by = num_att).index.tolist()
            self.presorted_col.append(arr)
            i+=1
        self.idx = list(range(len(data)))
        self.attributes = data.columns.tolist()
        # Start from the root
        self.root = Node(entropy = self.Node_entropy(self.idx), idx = self.idx,)
        self.root.presorted_col = self.presorted_col
        queue = [self.root]
        self.leaves = len(queue)
        while queue:
            curr_node = queue.pop(0) # pick and remove the first element of queue\
            can_split_leaf = (self.max_leaf_nodes is None) or (self.leaves < self.max_leaf_nodes)
            #Decide splitting or not
            if curr_node.depth < self.max_depth and curr_node.entropy > 0 and can_split_leaf:
                self.split(curr_node)
                if(not curr_node.children):
                    curr_node.label = self.Node_label(curr_node.idx)
                else:
                    self.leaves += len(curr_node.children) - 1  # this node is no longer leave node
                    queue += curr_node.children
            else:
                curr_node.label = self.Node_label(curr_node.idx)
    
    
    
    def filter_presort_cols(self,parent_presorted,child_idx):
        child_set = set(child_idx)
        return [
        [rid for rid in col_list if rid in child_set]
        for col_list in parent_presorted
        ]  # Each node has its own presort col, so we can pass from parent to children instead of sort from the begining, (using set increaase speed)
    
    
    def Node_label(self,idx):
        label = self.target.iloc[idx].mode()[0]
        return label    
    
    
    def Node_entropy(self,idx):
        freq = self.target.iloc[idx].value_counts()
        return Entropy_calc(freq)
    
    
    def get_threshold(self,sorted_idx,att):
        sub_data = self.data.loc[sorted_idx,att].values
        target = self.target.loc[sorted_idx].values  # .values convert Series into Numpy array
        arr = []
        for i in range(0,len(sub_data) - 1):
            if(target[i] == target[i+1]):
                continue
            thres = (sub_data[i+1] + sub_data[i])/2
            arr.append(thres)
        return arr


    #We split node,and compute Gain Ratio based on selected-feature
    def split_cat(self,node,att):
        idx = node.idx
        sub_data = self.data.iloc[idx,:]

        value = sub_data.loc[:,att].unique().tolist()
        splits = []
        split_info = 0
        for val in value:
            ids = sub_data[sub_data[att] == val].index.tolist()
            if len(ids) < self.min_sample_leaf:
                return [0, [], None, None, None]
            prob = len(ids) / len(idx)
            split_info += -prob*np.log2(prob)
            splits.append(ids)
        Sum = 0  
        for split in splits :
            #each split contains a list of idx just like a node
            entropy = self.Node_entropy(split)
            prob = len(split) / len(idx)
            Sum += entropy * prob
        IG = node.entropy - Sum
        if(split_info == 0 or IG < self.min_information_gain):
            return [0,None,None,None,None]
        return [IG/split_info,splits,att,None,value]  #Categorical don't need threshold so we put in None 
    def split_num(self,node,att):
        idx = node.idx
        sub_data = self.data.iloc[idx,:]
        sorted_idx = node.presorted_col[self.num_order[att]]
        threshold = self.get_threshold(sorted_idx,att)
        curr = 0
        best_thres = 0
        splits = []
        for thres in threshold :

            is_left = sub_data[att] <= thres
            left_idx = sub_data[is_left].index.tolist()
            right_idx = sub_data[~is_left].index.tolist()
            if len(left_idx) < self.min_sample_leaf or len(right_idx) < self.min_sample_leaf:
                continue
            # we don't need presorted idx of other num_features in children node to compute Gain Ratio, so we deal with it later
            prob_right = len(right_idx)/len(idx)
            prob_left = len(left_idx)/len(idx)


            split_info =- ( prob_left*np.log2(prob_left) + prob_right * np.log2(prob_right) )
            Sum = self.Node_entropy(left_idx)*prob_left + self.Node_entropy(right_idx)*prob_right
            IG = node.entropy - Sum
            if IG < self.min_information_gain:
                continue
            if(split_info == 0):
                continue

            if(curr < IG/split_info):
                curr = IG/split_info
                best_thres = thres
                splits = [left_idx,right_idx]
        return [curr,splits,att,best_thres,None]

    def Choosing_feature(self,node):
        #Categorical 
        Best_Cat = [0,[],None,None,None]  #[ Gain ratio, splits , att , None]
        for col in self.cat_cols:
            Curr = self.split_cat(node,col)
            if(Best_Cat[0] < Curr[0]):
                Best_Cat = Curr
        #Numerical
        Best_Num = [0 ,[],None,0,None] # [ Gain ratio, splits , att, threshold]
        for col in self.num_cols:
            Curr = self.split_num(node,col)
            if(Best_Num[0] < Curr[0]):
                Best_Num = Curr
        if(Best_Cat[0] > Best_Num[0]):
            return Best_Cat
        else:
            return Best_Num
        
    def split(self,node):
        children = []
        pack = self.Choosing_feature(node)
        att = pack[2]
        splits = pack[1]
        if not splits:
            return
        thres = pack[3]
        value = pack[4]
        if self.max_leaf_nodes is not None and self.leaves + len(splits) - 1 > self.max_leaf_nodes: 
            return
        for split in splits:
            arr = Node(idx = split, depth = node.depth + 1 , entropy = self.Node_entropy(split))
            arr.presorted_col = self.filter_presort_cols(node.presorted_col,arr.idx)
            children.append(arr)
        node.children = children
        node.thres = thres
        node.split_att = att
        node.order = value
    def predict(self,X):
        idx = X.shape[0]
        res = [None]*idx
        for i in range(idx):
            data_point = X.iloc[i, :]
            node = self.root
            while node.children:
                att = node.split_att
                if(node.thres is not None):
                    node = node.children[0] if data_point[att] <= node.thres else node.children[1]
                else:
                    cnt = 0
                    matched = False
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
