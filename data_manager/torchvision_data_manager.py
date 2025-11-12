import os
import random
import numpy as np
import torch
import torchvision.datasets as datasets
from torchvision import transforms
from torch.utils.data import Subset

from utils import distribute_data_dirichlet

class TorchVisionDataManager:
    def __init__(self, config):
        self.config = config
        self.collate_fn = None
        self.num_labels = {}
        self.train_dataset = []
        self.whole_train_dataset = []
        self.val_dataset = []
        self.test_dataset = []
        for dataset in config.dataset:
            print("Loading dataset {}".format(dataset))
            train_dataset, val_dataset, test_dataset = self.load_dataset(dataset)
            self.train_dataset.append(train_dataset)
            self.whole_train_dataset.append(train_dataset)
            self.val_dataset.append(val_dataset)
            self.test_dataset.append(test_dataset)
        print("Done loading datasets")
        if config.train_data_imb_rho != 1.0:
            assert len(config.dataset) == 1
            idxs = list(range(len(self.train_dataset[0])))
            np.random.shuffle(idxs)
            train_size = len(self.train_dataset[0])
            idxs_train = []
            num_classes = self.num_labels[config.dataset[0]]
            train_class_count = [int(train_size/num_classes * (config.train_data_imb_rho**(-_classes_idx/num_classes)))
                                for _classes_idx in range(num_classes)]
            k = 0
            while sum(train_class_count) != 0:
                if train_class_count[self.train_dataset[0][idxs[k]][1]] > 0:
                    idxs_train.append(idxs[k])
                    train_class_count[self.train_dataset[0][idxs[k]][1]] -= 1
                else:
                    pass
                k += 1
            self.train_dataset[0] = Subset(self.train_dataset[0], idxs_train)
            setattr(self.train_dataset[0], "targets", [self.train_dataset[0].dataset[idx][1] for idx in idxs_train])
        if len(config.dataset) == 1:
            if config.data_dist_strategy in ["even", "default"]:
                r = len(self.train_dataset[0]) % config.num_clients
                sizes = [len(self.train_dataset[0]) // config.num_clients] * config.num_clients
                while r > 0:
                    sizes[r] += 1
                    r -= 1
            elif config.data_dist_strategy == "random":
                min_val = len(self.train_dataset[0]) // config.num_clients // 2
                sizes = [random.random() for _ in range(config.num_clients)]
                s = sum(sizes)
                sizes = [x / s * (len(self.train_dataset[0]) - config.num_clients * min_val) for x in sizes]
                sizes = [int(round(x)) + min_val for x in sizes]
                while sum(sizes) != len(self.train_dataset[0]):
                    if sum(sizes) < len(self.train_dataset[0]):
                        sizes[random.randint(0, config.num_clients-1)] += 1
                    else:
                        idx = random.randint(0, config.num_clients-1)
                        if sizes[idx] > min_val:
                            sizes[idx] -= 1
            sizes[-1] = len(self.train_dataset[0]) - sum(sizes[:-1])
            if self.config.dirichlet_alpha <= 0:
                indices = np.random.permutation(len(self.train_dataset[0])).tolist()
                partitioned_train_ds = []
                start = 0
                for size in sizes:
                    partitioned_train_ds.append(
                        Subset(self.train_dataset[0], indices[start:start+size]))
                    start += size
                self.train_dataset = partitioned_train_ds
            else:
                indices_per_worker = distribute_data_dirichlet(self.train_dataset[0].targets, self.config.dirichlet_alpha,
                                                                self.config.num_clients, sizes, seed=self.config.seed)
                indices_per_worker = np.array_split(np.concatenate(indices_per_worker), np.cumsum(sizes)[:-1])
                partitioned_train_ds = [Subset(self.train_dataset[0], indices.tolist()) for indices in indices_per_worker]
                self.train_dataset = partitioned_train_ds
        else:
            raise ValueError("Only 1 dataset is supported as of now")
        
        if config.use_proxy_data:
            assert len(config.dataset) == 1
            if config.proxy_data_kind == "test":
                assert self.test_dataset[0] is not None
                proxy_data = self.test_dataset[0]
            elif config.proxy_data_kind == "val":
                assert self.val_dataset[0] is not None
                proxy_data = self.val_dataset[0]
            else:
                raise ValueError("Unsupported proxy_data_kind: {}".format(config.proxy_data_kind))
            idxs = list(range(len(proxy_data)))
            np.random.shuffle(idxs)
            prox_size = config.num_proxy_data
            idxs_prox = []
            num_classes = self.num_labels[config.dataset[0]]
            prox_class_count = [int(prox_size/num_classes * (config.proxy_data_imb_rho**(-_classes_idx/num_classes)))
                                for _classes_idx in range(num_classes)]
            k = 0
            while sum(prox_class_count) != 0:
                if prox_class_count[proxy_data[idxs[k]][1]] > 0:
                    idxs_prox.append(idxs[k])
                    prox_class_count[proxy_data[idxs[k]][1]] -= 1
                else:
                    pass
                k += 1
            idxs_test = [idx for idx in idxs if idx not in idxs_prox]
            self.proxy_dataset = Subset(proxy_data, idxs_prox)
            if config.proxy_data_kind == "test":
                self.test_dataset[0] = Subset(proxy_data, idxs_test)
            elif config.proxy_data_kind == "val":
                self.val_dataset[0] = Subset(proxy_data, idxs_test)
    
    def load_dataset(self, dataset):
        data_dir = os.environ.get("DATA_DIR", "./data")
        if dataset == "cifar10":
            self.num_labels[dataset] = 10
            train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                                  transforms.RandomHorizontalFlip(),
                                                  transforms.ToTensor(),
                                                  transforms.Normalize((0.49139968, 0.48215827, 0.44653124),
                                                                       (0.24703233, 0.24348505, 0.26158768))])
            train_dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_transform)
            test_transform = transforms.Compose([transforms.ToTensor(),
                                                 transforms.Normalize((0.49139968, 0.48215827, 0.44653124),
                                                                      (0.24703233, 0.24348505, 0.26158768))])
            test_dataset = datasets.CIFAR10(root=data_dir, train=False, download=False, transform=test_transform)
            return train_dataset, None, test_dataset
        elif dataset == "cifar100":
            self.num_labels[dataset] = 100
            train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                                  transforms.RandomHorizontalFlip(),
                                                  transforms.ToTensor(),
                                                  transforms.Normalize((0.5071, 0.4867, 0.4408),
                                                                       (0.2675, 0.2565, 0.2761))])
            train_dataset = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=train_transform)
            test_transform = transforms.Compose([transforms.ToTensor(),
                                                 transforms.Normalize((0.5071, 0.4867, 0.4408),
                                                                      (0.2675, 0.2565, 0.2761))])
            test_dataset = datasets.CIFAR100(root=data_dir, train=False, download=False, transform=test_transform)
            return train_dataset, None, test_dataset
        elif dataset == "fashion_mnist":
            self.num_labels[dataset] = 10
            train_transform = transforms.Compose([transforms.ToTensor(),
                                                  transforms.Normalize((0.5,), (0.5,))])
            train_dataset = datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=train_transform)
            test_transform = transforms.Compose([transforms.ToTensor(),
                                                 transforms.Normalize((0.5,), (0.5,))])
            test_dataset = datasets.FashionMNIST(root=data_dir, train=False, download=False, transform=test_transform)
            return train_dataset, None, test_dataset
        elif dataset == "ham10000":
            transform_train=transforms.Compose([
                transforms.Resize((56, 56)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(20),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
            transform_test=transforms.Compose([
                transforms.Resize((56, 56)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
            train_dataset = datasets.ImageFolder(os.path.join(data_dir, "HAM10000/train"), transform=transform_train)
            test_dataset = datasets.ImageFolder(os.path.join(data_dir, "HAM10000/test"), transform=transform_test)
            self.num_labels[dataset] = len(train_dataset.classes)
            return train_dataset, None, test_dataset
        else:
            raise ValueError("Unsupported dataset: {}".format(dataset))
    
    @staticmethod
    def loss_func(logits, targets, reduction='mean'):
        return torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets, reduction=reduction)
    
    def model_prob_sample(self, logits):
        return torch.distributions.Categorical(logits=logits).sample()

    def count_examples(self, inputs):
        return inputs.numel()
    
    def get_class_dist(self, id):
        assert len(self.config.dataset) == 1
        train_ds = self.train_dataset[id]
        unique, counts = np.unique(np.array(train_ds.dataset.targets)[train_ds.indices], return_counts=True)
        return dict(zip(unique, counts))
    
    def compute_metrics(self, client_id, preds, labels):
        preds = torch.argmax(preds, dim=1)
        correct = (preds == labels).sum().item()
        result = {'accuracy': 100 * correct / labels.numel()}
        result['key_score'] = result['accuracy']
        return result