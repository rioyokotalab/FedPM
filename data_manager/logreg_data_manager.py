import os
import numpy as np
import torch
from torch.utils.data import Subset

from model import LogisticRegression_FedNL

# default data set parameters for each data set
default_dataset_parameters = {
    'a1a': {
        'N':1600,
        'n':16,
        'm':100,
        'd':123
    },
    'a9a': {
        'N':32560, 
        'n':80,
        'm':407,
        'd':123
    },
    'w7a': {
        'N':24600, 
        'n':50,
        'm':492,
        'd':300
    },
    'w8a': {
        'N':49700, 
        'n':142,
        'm':350,
        'd':300
    },
    'phishing': {
        'N':11000, 
        'n':100,
        'm':110,
        'd':68    
    },
    'madelon': {
        'N':2000,
        'n':10,
        'm':200,
        'd':500
    },
    'epsilon': {
        'N':400000,
        'n':100,
        'm':4000,
        'd':2000
    },
    'gisette': {
        'N':6000,
        'n':10,
        'm':600,
        'd':5000
    },
    'real-sim': {
        'N':72309,
        'n':100,
        'm':723,
        'd':20958
    },
}

class LogRegDataManager:
    # Implements dataset and configuration used FedNL
    def __init__(self, config):
        self.config = config
        self.collate_fn = None
        self.num_labels = {}
        self.whole_train_dataset = []
        self.train_dataset = []
        self.val_dataset = []
        self.test_dataset = []
        for dataset in config.dataset:
            print("Loading dataset {}".format(dataset))
            train_dataset, val_dataset, test_dataset = self.load_dataset(dataset)
            self.whole_train_dataset.append(train_dataset)
            self.val_dataset.append(val_dataset)
            self.test_dataset.append(test_dataset)
            self.num_labels[dataset] = 2
            config.num_clients = default_dataset_parameters[dataset]['n']
        print("Done loading datasets")
        assert config.train_data_imb_rho == 1.0, "Only balanced data is supported for logistic regression"
        assert config.data_dist_strategy != "random", "Random data distribution is not supported for logistic regression yet"
        assert len(config.dataset) == 1, "Only one dataset is supported for logistic regression"
        assert config.dirichlet_alpha <= 0, "Non-IID data is not supported for logistic regression"
        assert not config.use_proxy_data, "Proxy data is not supported for logistic regression"
        A, b = self.whole_train_dataset[0].tensors
        m = default_dataset_parameters[config.dataset[0]]['m']
        indices = torch.randperm(len(b))
        self.train_dataset = [Subset(self.whole_train_dataset[0], indices[i:i+m].tolist()) for i in range(0, len(b), m)]

        # Find the solution of the problem using Newton method on whole dataset
        x0 = torch.zeros(A.shape[1], device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        A = A.to(device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        b = b.to(device=torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
        logreg = LogisticRegression_FedNL(x0, lmb=config.logreg_lambda)
        print(f"f(x0) = {logreg(A, b).loss.item()}")
        # Iterate for 20 steps
        with torch.no_grad():
            for k in range(20):
                # Compute gradient
                g = logreg.gradient(A, b)
                # Compute Hessian
                H = logreg.hessian(A, b)
                s = torch.linalg.solve(H, g)
                logreg.x -= s
            self.x_opt = logreg.x
            self.f_opt = logreg(A, b).loss.item()
            print(f"f(x*) = {self.f_opt}")
            if config.logreg_strict_assumption:
                d = A.shape[1]
                u = torch.randn_like(self.x_opt)
                u /= torch.linalg.vector_norm(u)
                L_star = max([(3**0.5) / 18 * torch.linalg.vector_norm(A[train_subset.indices], dim=1).pow(3).mean()
                        for train_subset in self.train_dataset])
                L_inf = max([(3**0.5) / 18 * torch.linalg.vector_norm(A[train_subset.indices], dim=1, ord=float('inf')).pow(3).mean()
                             for train_subset in self.train_dataset])
                init_bound = min([config.logreg_lambda/((2**0.5)*L_star), config.logreg_lambda/((L_star+8*(d**2)*(L_inf**2))**0.5)])
                self.x_init = self.x_opt + init_bound * u
            else:
                self.x_init = logreg.x + torch.normal(mean=torch.zeros_like(logreg.x), std=config.logreg_init_sigma)
    
    def load_dataset(self, dataset):
        N = default_dataset_parameters[dataset]['N']
        d = default_dataset_parameters[dataset]['d']
        if dataset == 'phishing':
            labels = ['1', '0']
        elif dataset in ["madelon", "gisette", "epsilon", "real-sim"]:
            labels = ['1', '-1']
        else:
            labels = ['+1', '-1']
        b = torch.zeros(N)
        A = torch.zeros(N, d)
        with open(os.path.join("./data", f"{dataset}.txt"), 'r') as f:
            for i, line in enumerate(f):
                line = line.split()
                if i < N:
                    for c in line:
                        # labels of classes depend on the data set
                        # look carefully what they exactly are
                        # for a1a, a9a, w8a, w7a they are {+1, -1}
                        # for phishing they are {1, 0}
                        if c == labels[0]: 
                            b[i] = 1
                        elif c == labels[1]:
                            b[i] = -1
                        elif c == '\n':
                            continue
                        else:
                            c = c.split(':')
                            A[i][int(c[0]) - 1] = float(c[1])
        train_dataset = torch.utils.data.TensorDataset(A, b)
        return train_dataset, None, None
    
    @staticmethod
    def loss_func(logits, targets, reduction='mean'):
        z = targets * logits
        with torch.no_grad():
            tmp = torch.minimum(torch.zeros_like(z), z)
        loss = torch.log((torch.exp(tmp) + torch.exp(tmp - z)) / torch.exp(tmp))
        if reduction == 'mean':
            ans = torch.sum(loss) / targets.shape[0]
        elif reduction == 'sum':
            ans = torch.sum(loss)
        else:
            raise ValueError("reduction must be 'mean' or 'sum'")
        return ans
    
    def model_prob_sample(self, logits):
        y_sample = torch.distributions.Bernoulli(logits=logits).sample()
        y_sample[y_sample == 0] = -1
        return y_sample

    def get_class_dist(self, id):
        assert len(self.config.dataset) == 1
        train_ds = self.train_dataset[id]
        unique, counts = np.unique(np.array(train_ds.dataset.tensors[1], dtype=int)[train_ds.indices], return_counts=True)
        return dict(zip(unique, counts))
    
    def compute_metrics(self, client_id, preds, labels):
        return {f"f_{client_id}(xk) - f_{client_id}(x*)": preds.sum().item() / labels.numel()}
    
    def count_examples(self, input):
        return input.numel()