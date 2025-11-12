import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.datasets as datasets
from torchvision import transforms
from torch.utils.data import Subset
from typing import List, Dict, Tuple, Optional, Any

from utils import distribute_data_dirichlet

class FemnistDataset(Dataset):
    """
    Custom PyTorch Dataset for FEMNIST data, optimized to accept
    pre-processed tensors.

    Args:
        data_tensor (torch.Tensor): Tensor containing image data (N, C, H, W).
        label_tensor (torch.Tensor): Tensor containing corresponding labels (N,).
        transform (callable, optional): Optional transform to be applied *after*
                                       initial tensor creation.
    """
    def __init__(self, data_tensor: torch.Tensor, label_tensor: torch.Tensor, transform: Optional[callable] = None):
        if data_tensor.shape[0] != label_tensor.shape[0]:
            raise ValueError("Number of samples in data_tensor and label_tensor must be the same.")

        self.data_tensor = data_tensor
        self.label_tensor = label_tensor
        self.transform = transform

    def __len__(self) -> int:
        """Returns the total number of samples."""
        return self.label_tensor.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fetches the sample tensor at the given index.

        Args:
            idx (int): The index of the sample to fetch.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing the image tensor
                                               and the label tensor.
        """
        image = self.data_tensor[idx]
        label = self.label_tensor[idx]

        # Apply transform if provided
        if self.transform:
            image = self.transform(image) # Assume transform works on tensors

        return image, label

class FEMNISTDataManager:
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
            self.train_dataset = list(train_dataset.values())
            # self.whole_train_dataset.append(train_dataset)
            self.val_dataset.append(val_dataset)
            self.test_dataset.append(test_dataset)
        print("Done loading datasets")
        assert config.train_data_imb_rho == 1.0
        assert len(config.dataset) == 1 and config.data_dist_strategy == "default"
    
    def load_dataset(self, dataset):
        data_dir = os.environ.get("DATA_DIR", "./data")
        user_datasets = {}
        user_tensors = torch.load(os.path.join(data_dir, "femnist", "femnist_train_cache.pt"))
        for user_id, (img_tensor, lbl_tensor) in user_tensors.items():
            user_datasets[user_id] = FemnistDataset(img_tensor, lbl_tensor, transform=transforms.Normalize((0.5,), (0.5,)))
        img_tensor_test, lbl_tensor_test = torch.load(os.path.join(data_dir, "femnist", "femnist_test_cache.pt"))
        test_dataset = FemnistDataset(img_tensor_test, lbl_tensor_test, transform=transforms.Normalize((0.5,), (0.5,)))
        self.num_labels[dataset] = 62
        return user_datasets, None, test_dataset
    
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
        unique, counts = np.unique(np.array(train_ds.label_tensor), return_counts=True)
        return dict(zip(unique, counts))
    
    def compute_metrics(self, client_id, preds, labels):
        preds = torch.argmax(preds, dim=1)
        correct = (preds == labels).sum().item()
        result = {'accuracy': 100 * correct / labels.numel()}
        result['key_score'] = result['accuracy']
        return result