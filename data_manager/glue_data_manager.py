from collections import OrderedDict
import os
import random
import numpy as np
from transformers import AutoTokenizer
from datasets import load_dataset
from evaluate import load

from utils import distribute_data_dirichlet

from .data_utils import DataCollatorWithPaddingExcludeStr, get_dataset_digest
from torch.utils.data import Subset

task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}

key_met_map = {
    "cola": "matthews_correlation",
    "sst2": "accuracy",
    "mrpc": "accuracy",
    "stsb": "pearson",
    "mnli": "accuracy",
    "qnli": "accuracy",
    "qqp": "accuracy",
    "rte": "accuracy",
    "wnli": "accuracy",
}

glue_ratio = OrderedDict(cola=0.009009607016346047, mnli=0.41376338376015964, mrpc=0.003864722083494012, qnli=0.1103605739344093,
                         qqp=0.38335977949590033, rte=0.00262354361720286, sst2=0.07096105986947607, stsb=0.006057330223011744)
mnli_num_samples = 392702

class GLUEDataManager:
    def __init__(self, config):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model)
        self.collate_fn = DataCollatorWithPaddingExcludeStr(self.tokenizer)
        self.metrics = {}
        self.num_labels = {}
        self.train_dataset = []
        self.val_dataset = []
        self.test_dataset = []
        for dataset in config.dataset:
            print("Loading dataset {}".format(dataset))
            train_dataset, val_dataset, test_dataset = self.load_dataset(dataset)
            self.train_dataset.append(train_dataset)
            self.val_dataset.append(val_dataset)
            self.test_dataset.append(test_dataset)
        print("Done loading datasets")
        if config.train_data_imb_rho != 1.0:
            raise NotImplementedError("Imbalanced data not supported for GLUE tasks")
        if len(config.dataset) == 1:
            if config.data_dist_strategy == "glue_ratio":
                assert config.num_clients == len(glue_ratio)
                sizes = [round(len(self.train_dataset[0]) * ratio) for ratio in glue_ratio.values()]
            elif config.data_dist_strategy in ["even", "default"]:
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
                indices_per_worker = distribute_data_dirichlet(self.train_dataset[0].select_columns("label").to_dict()["label"],
                                                               self.config.dirichlet_alpha, self.config.num_clients, sizes, seed=self.config.seed)
                indices_per_worker = np.array_split(np.concatenate(indices_per_worker), np.cumsum(sizes)[:-1])
                partitioned_train_ds = [Subset(self.train_dataset[0], indices.tolist()) for indices in indices_per_worker]
                self.train_dataset = partitioned_train_ds
        elif config.data_dist_strategy == "mnli_scale":
            total_size = sum([len(ds) for ds in self.train_dataset])
            self.train_dataset = [Subset(ds, np.random.choice(len(ds), min(len(ds), round(len(ds)*mnli_num_samples/total_size)),
                                                              replace=False).tolist()) for ds in self.train_dataset]
        elif config.data_dist_strategy == "even":
            min_size = min([len(ds) for ds in self.train_dataset])
            self.train_dataset = [Subset(ds, np.random.choice(len(ds), min_size, replace=False).tolist()) for ds in self.train_dataset]
        
        if config.use_proxy_data:
            raise NotImplementedError("Proxy data not supported for GLUE tasks")
    
    def load_dataset(self, dataset_name):
        # Load the dataset
        # Set HF_DATASETS_CACHE environment variable (eg. ~/.cache/huggingface/datasets) to use cache
        raw_datasets = load_dataset("glue", dataset_name)

        if dataset_name == "stsb":
            label2id = None
            self.num_labels[dataset_name] = 1
        else:
            label_list = raw_datasets["train"].unique("label")
            label_list.sort()  # Let's sort it for determinism
            self.num_labels[dataset_name] = len(label_list)
            label2id = {v: i for i, v in enumerate(label_list)}
        
        max_seq_length = self.config.max_seq_length
        sentence1_key, sentence2_key = task_to_keys[dataset_name]

        def preprocess_function(examples):
            # Tokenize the texts
            args = (
                (examples[sentence1_key],)
                if sentence2_key is None
                else (examples[sentence1_key], examples[sentence2_key])
            )
            result = self.tokenizer(*args, max_length=max_seq_length, truncation=True)

            # Map labels to IDs (not necessary for GLUE tasks)
            if label2id is not None and "label" in examples:
                result["label"] = [(label2id[lbl] if lbl != -1 else -1) for lbl in examples["label"]]
            return result

        arr_cache_names = None
        if os.getenv("HF_DATASETS_CACHE", None) is not None:
            arr_cache_names = {
                k: os.path.join(
                    os.getenv("HF_DATASETS_CACHE"),
                    "{}-{}-{}".format(
                        k, self.tokenizer.name_or_path.split("/")[-1], get_dataset_digest(v)
                    ),
                )
                for k, v in raw_datasets.items()
            }

        raw_datasets = raw_datasets.map(
            preprocess_function, batched=True, cache_file_names=arr_cache_names
        )
        train_dataset = raw_datasets["train"]
        val_dataset = raw_datasets["validation_matched" if dataset_name == "mnli" else "validation"]
        test_dataset = None

        return train_dataset, val_dataset, test_dataset
    
    def count_examples(self, inputs):
        return inputs["input_ids"].size(0)
    
    def get_class_dist(self, id):
        assert len(self.config.dataset) == 1 and self.config.dataset != ["stsb"]
        train_ds = self.train_dataset[id]
        unique, counts = np.unique(train_ds.dataset.select_columns("label").select(train_ds.indices).to_dict()["label"], return_counts=True)
        return dict(zip(unique, counts))

    def compute_metrics(self, client_id, preds, labels):
        dataset_name = self.config.dataset[client_id]
        preds = preds.cpu().numpy()
        labels = labels.cpu().numpy()
        if not dataset_name in self.metrics:
            metric = load("glue", dataset_name)
            self.metrics[dataset_name] = metric
        else:
            metric = self.metrics[dataset_name]
        preds = np.squeeze(preds) if dataset_name == "stsb" else np.argmax(preds, axis=1)
        result = metric.compute(predictions=preds, references=labels)
        if len(result) > 1:
            result["combined_score"] = np.mean(list(result.values())).item()
        result["key_score"] = result[key_met_map[dataset_name]]
        return result
