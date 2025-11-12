import hashlib
import json
import torch
from transformers.data.data_collator import DataCollatorWithPadding


def get_random_batch(dataset, batch_size):
    """
    Efficiently extract a random batch from a PyTorch dataset
    
    Args:
        dataset: PyTorch Dataset object
        batch_size: Number of samples to include in the batch
    
    Returns:
        tuple: (batch_data, batch_labels) or just batch_data depending on dataset
    """
    dataset_size = len(dataset)
    indices = torch.randperm(dataset_size)[:batch_size]
    
    # Try tensor indexing first
    try:
        batch = dataset[indices]
        if isinstance(batch, tuple):
            return batch
        return batch
        
    # Fallback for datasets that don't support tensor indexing
    except:
        if isinstance(dataset[0], tuple):
            # Get first sample to determine shapes and types
            first_data, first_label = dataset[0]
            
            # Preallocate tensor for data
            batch_data = torch.empty((batch_size,) + first_data.shape, 
                                   dtype=first_data.dtype)
            
            # For labels, determine dtype based on the type of label
            if isinstance(first_label, torch.Tensor):
                label_dtype = first_label.dtype
                label_shape = first_label.shape
                batch_labels = torch.empty((batch_size,) + label_shape, 
                                         dtype=label_dtype)
            else:
                # For integer/float labels, use appropriate dtype
                if isinstance(first_label, int):
                    label_dtype = torch.long  # for classification
                else:
                    label_dtype = torch.float  # for regression
                batch_labels = torch.empty(batch_size, dtype=label_dtype)
            
            # Fill tensors
            for i, idx in enumerate(indices):
                batch_data[i], label = dataset[idx]
                batch_labels[i] = label  # Automatic conversion to tensor
                
            return batch_data, batch_labels
        else:
            # For datasets returning single tensors
            first_data = dataset[0]
            batch_data = torch.empty((batch_size,) + first_data.shape,
                                   dtype=first_data.dtype)
            
            for i, idx in enumerate(indices):
                batch_data[i] = dataset[idx]
                
            return batch_data

def get_dataset_digest(dataset):
    s = json.dumps(
        dataset.to_dict() if not type(dataset) is dict else dataset, sort_keys=True
    ).encode("utf-8")
    md5 = hashlib.md5(s).hexdigest()
    return md5


def remove_feature_str(features):
    # for dict item in features, remove key with value type str
    # self.tokenizer.pad will raise exception otherwise
    cache = {}
    for f in features:
        rm_keys = []
        for k, v in f.items():
            if type(v) is str:
                if k not in cache:
                    cache[k] = []
                cache[k].append(v)
                rm_keys.append(k)
        for k in rm_keys:
            f.pop(k)
    return cache


def add_cached_feature_to_batch(batch, cache):
    for k, v in cache.items():
        batch[k] = v


class DataCollatorWithPaddingExcludeStr(DataCollatorWithPadding):
    def __call__(self, features):
        cache = remove_feature_str(features)

        if "labels" in features[0] and type(features[0]["labels"]) is list:
            labels = [x["labels"] for x in features]
            max_t = max([len(x) for x in labels])
            # is seq2seq, pad with -100
            for i, feat in enumerate(features):
                feat["labels"] += [-100] * (max_t - len(feat["labels"]))

        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )

        add_cached_feature_to_batch(batch, cache)

        if "label" in batch:
            batch["labels"] = batch["label"]
            del batch["label"]
        if "label_ids" in batch:
            batch["labels"] = batch["label_ids"]
            del batch["label_ids"]

        return batch
