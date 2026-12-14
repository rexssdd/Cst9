import math
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import MinMaxScaler
EULER_GAMMA = 0.5772156649015329

def c_factor(n):
    n = int(n)
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (np.log(n - 1) + EULER_GAMMA) - 2.0 * (n - 1) / n

class IsolationNode:
    __slots__ = ('feature', 'threshold', 'left', 'right', 'size', 'is_leaf')

    def __init__(self, feature=None, threshold=None, left=None, right=None, size=0, is_leaf=False):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.size = int(size)
        self.is_leaf = bool(is_leaf)

class IsolationTree:

    def __init__(self, height_limit, rng):
        self.height_limit = int(height_limit)
        self.rng = rng
        self.root = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.root = self._build(X, 0)
        return self

    def _build(self, X, height):
        n_samples = X.shape[0]
        if height >= self.height_limit or n_samples <= 1:
            return IsolationNode(size=n_samples, is_leaf=True)
        minimums = np.min(X, axis=0)
        maximums = np.max(X, axis=0)
        valid_features = np.where(maximums > minimums)[0]
        if len(valid_features) == 0:
            return IsolationNode(size=n_samples, is_leaf=True)
        feature = int(self.rng.choice(valid_features))
        threshold = float(self.rng.uniform(minimums[feature], maximums[feature]))
        left_mask = X[:, feature] < threshold
        right_mask = ~left_mask
        if left_mask.sum() == 0 or right_mask.sum() == 0:
            return IsolationNode(size=n_samples, is_leaf=True)
        left = self._build(X[left_mask], height + 1)
        right = self._build(X[right_mask], height + 1)
        return IsolationNode(feature=feature, threshold=threshold, left=left, right=right, size=n_samples, is_leaf=False)

    def path_length(self, x):
        node = self.root
        depth = 0
        while not node.is_leaf:
            if x[node.feature] < node.threshold:
                node = node.left
            else:
                node = node.right
            depth += 1
        if node.size > 1:
            return float(depth) + c_factor(node.size)
        return float(depth)

class CustomIsolationForest:

    def __init__(self, n_trees=100, sample_size=256, random_state=42):
        self.n_trees = int(n_trees)
        self.sample_size = int(sample_size)
        self.random_state = int(random_state)
        self.trees = []
        self.actual_sample_size = None
        self.height_limit = None

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_samples = X.shape[0]
        self.actual_sample_size = min(self.sample_size, n_samples)
        self.height_limit = int(math.ceil(math.log2(self.actual_sample_size)))
        master_rng = np.random.default_rng(self.random_state)
        self.trees = []
        for _ in range(self.n_trees):
            sample_indices = master_rng.choice(n_samples, size=self.actual_sample_size, replace=False)
            X_sample = X[sample_indices]
            tree_seed = int(master_rng.integers(0, np.iinfo(np.int32).max))
            tree = IsolationTree(height_limit=self.height_limit, rng=np.random.default_rng(tree_seed))
            tree.fit(X_sample)
            self.trees.append(tree)
        return self

    def mean_path_length(self, X):
        X = np.asarray(X, dtype=np.float64)
        total = np.zeros(len(X))
        for tree in self.trees:
            stack = [(tree.root, np.arange(len(X)), 0)]
            while stack:
                node, rows, depth = stack.pop()
                if not len(rows):
                    continue
                if node.is_leaf:
                    total[rows] += depth + c_factor(node.size)
                else:
                    left = X[rows, node.feature] < node.threshold
                    stack.append((node.left, rows[left], depth + 1))
                    stack.append((node.right, rows[~left], depth + 1))
        return total / len(self.trees)

    def anomaly_score(self, X):
        paths = self.mean_path_length(X)
        normalizer = c_factor(self.actual_sample_size)
        return np.power(2.0, -(paths / normalizer))

class IFScoreAugmenter(TransformerMixin, BaseEstimator):
    """Train-only IF and score normalization; cloned inside each CV fold."""
    def __init__(self, n_trees=100, sample_size=256, random_state=42):
        self.n_trees=n_trees; self.sample_size=sample_size; self.random_state=random_state
    def fit(self, X, y=None):
        self.n_features_in_=np.asarray(X).shape[1]
        self.if_scaler_=MinMaxScaler().fit(X)
        values=self.if_scaler_.transform(X)
        self.forest_=CustomIsolationForest(self.n_trees,self.sample_size,self.random_state).fit(values)
        self.score_scaler_=MinMaxScaler(clip=True).fit(self.forest_.anomaly_score(values).reshape(-1,1))
        return self
    def transform(self, X):
        values=np.asarray(X,dtype=float)
        scores=self.forest_.anomaly_score(self.if_scaler_.transform(values))
        normalized=self.score_scaler_.transform(scores.reshape(-1,1))
        return np.column_stack([values,normalized])



# CUDA RBF-SVM adapter for sklearn cloning / imblearn Pipeline.
from sklearn.base import ClassifierMixin
class GPUSVC(ClassifierMixin, BaseEstimator):
    def __init__(self, C=1.0, gamma='scale', kernel='rbf', cache_size=512):
        self.C=C; self.gamma=gamma; self.kernel=kernel; self.cache_size=cache_size
    def fit(self, X, y):
        from cuml.svm import SVC
        X=np.ascontiguousarray(X,dtype=np.float64)
        y=np.asarray(y,dtype=np.int32)
        self.classes_=np.unique(y)
        self.n_features_in_=X.shape[1]
        self.model_=SVC(C=self.C,gamma=self.gamma,kernel=self.kernel,
                        cache_size=self.cache_size,output_type='numpy')
        self.model_.fit(X,y)
        return self
    def predict(self,X):
        return np.asarray(self.model_.predict(np.ascontiguousarray(X,dtype=np.float64))).ravel().astype(int)
    def decision_function(self,X):
        return np.asarray(self.model_.decision_function(np.ascontiguousarray(X,dtype=np.float64))).ravel()

# CUDA path scoring: retain exact fitted tree structure and c(n) correction.
# Each CUDA thread traverses every tree for one observation.
_cuda_kernel = None
def gpu_mean_path_length(self, X):
    import cupy as cp
    global _cuda_kernel
    if _cuda_kernel is None:
        _cuda_kernel = cp.RawKernel(r"""
        extern "C" __global__ void score(const double* x, const int n, const int d,
            const int* roots, const int nt, const int* feature, const double* threshold,
            const int* left, const int* right, const double* leaf, double* result) {
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i >= n) return;
            double total = 0.0;
            for (int t=0; t<nt; ++t) {
                int node=roots[t], depth=0;
                while(feature[node]>=0) {
                    node = x[i*d+feature[node]] < threshold[node] ? left[node] : right[node];
                    ++depth;
                }
                total += depth + leaf[node];
            }
            result[i] = total / nt;
        }""", 'score')
    roots=[]; feat=[]; thresh=[]; left=[]; right=[]; leaf=[]
    def pack(node):
        i=len(feat)
        feat.append(-1 if node.is_leaf else node.feature)
        thresh.append(0.0 if node.is_leaf else node.threshold)
        left.append(-1); right.append(-1)
        leaf.append(c_factor(node.size) if node.is_leaf else 0.0)
        if not node.is_leaf:
            left[i]=pack(node.left); right[i]=pack(node.right)
        return i
    for tree in self.trees: roots.append(pack(tree.root))
    X=np.ascontiguousarray(X,dtype=np.float64)
    if not len(X): return np.empty(0,dtype=np.float64)
    arrays=[cp.asarray(v,dtype=d) for v,d in zip([roots,feat,thresh,left,right,leaf],
                    [cp.int32,cp.int32,cp.float64,cp.int32,cp.int32,cp.float64])]
    gx=cp.asarray(X); result=cp.empty(len(X),dtype=cp.float64)
    r,f,t,l,rr,b=arrays
    _cuda_kernel(((len(X)+127)//128,), (128,), (gx,np.int32(len(X)),np.int32(X.shape[1]),r,np.int32(len(roots)),f,t,l,rr,b,result))
    return cp.asnumpy(result)

# Keep CPU implementation for explicit parity check; CUDA is used in training/inference.
CustomIsolationForest.cpu_mean_path_length = CustomIsolationForest.mean_path_length
def selected_mean_path_length(self, X):
    import os
    if os.environ.get('CST9_IF_GPU','0') == '1':
        return gpu_mean_path_length(self, X)
    return self.cpu_mean_path_length(X)
CustomIsolationForest.mean_path_length = selected_mean_path_length

from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer, OneHotEncoder
from sklearn.svm import SVC

class FeatureMap:
    """Fits all feature transformations only on real training rows."""
    def __init__(self, augmented, preprocessing, weight=1., seed=42):
        self.augmented=augmented; self.preprocessing=preprocessing; self.weight=weight; self.seed=seed
    def raw_transform(self, X):
        X=np.asarray(np.asarray(X)[:,:9],dtype=float).copy()
        if self.preprocessing=='log_standard':
            cols=[2,3,4,6,7,8]
            # Signed log1p remains defined for all finite values.
            X[:,cols]=np.sign(X[:,cols])*np.log1p(np.abs(X[:,cols]))
        return X
    def fit(self, X):
        raw=np.asarray(X); self.one_hot_=raw.shape[1]>9
        if self.one_hot_:
            self.encoder_=OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float64)
            self.encoder_.fit(raw[:,9:].astype(str))
        X=np.asarray(raw[:,:9],dtype=float)
        if self.augmented:
            self.if_scaler_=MinMaxScaler().fit(X)
            v=self.if_scaler_.transform(X)
            self.forest_=CustomIsolationForest(100,256,self.seed).fit(v)
            s=self.forest_.anomaly_score(v).reshape(-1,1)
            self.score_scaler_=StandardScaler().fit(s)
        self.scaler_=RobustScaler() if self.preprocessing=='robust' else StandardScaler()
        self.scaler_.fit(self.raw_transform(X))
        return self
    def raw_score(self,X):
        return self.forest_.anomaly_score(self.if_scaler_.transform(np.asarray(np.asarray(X)[:,:9],dtype=float)))
    def transform(self,X):
        z=self.scaler_.transform(self.raw_transform(X))
        if self.one_hot_:
            z=np.column_stack([z,self.encoder_.transform(np.asarray(X)[:,9:].astype(str))])
        if self.augmented:
            score=self.score_scaler_.transform(self.raw_score(X).reshape(-1,1))*self.weight
            z=np.column_stack([z,score])
        return z

class HybridPredictor:
    def __init__(self, feature_map, svc):
        self.feature_map=feature_map; self.svc=svc
    def decision_function(self,X):
        return np.asarray(self.svc.decision_function(self.feature_map.transform(X))).ravel()
