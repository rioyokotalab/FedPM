from data_manager.logreg_data_manager import LogRegDataManager
from .glue_data_manager import GLUEDataManager
from .torchvision_data_manager import TorchVisionDataManager
from .femnist_data_manager import FEMNISTDataManager

glue_tasks = ['cola', 'sst2', 'mrpc', 'qqp', 'stsb', 'mnli', 'qnli', 'rte', 'wnli']
torchvision_tasks = ['cifar10', 'cifar100', 'mnist', 'fashion_mnist', 'ham10000']
logreg_tasks = ['a1a', 'a9a', 'w7a', 'w8a', 'phishing', 'madelon', 'gisette', 'epsilon', 'real-sim']

def get_dm_class(dataset_name):
    if dataset_name in glue_tasks:
        return GLUEDataManager
    elif dataset_name in torchvision_tasks:
        return TorchVisionDataManager
    elif dataset_name in logreg_tasks:
        return LogRegDataManager
    elif dataset_name == "femnist":
        return FEMNISTDataManager
    else:
        raise ValueError("Unsupported dataset: {}".format(dataset_name))
