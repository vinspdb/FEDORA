import torch
import numpy as np
import random
import json
import time
import copy
import argparse
import os
from neural_network.memory_consumption import GPUMemoryMonitor
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
import numpy as np
import math
from sklearn.preprocessing import LabelEncoder
from hyperopt import Trials, STATUS_OK, tpe, fmin, hp
import hyperopt

from time import perf_counter
from torch.utils.data import Dataset, DataLoader, random_split
from vit_pytorch import ViT

# ========================================
# SEED and DEVICE
# ========================================
seed = 123

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ========================================
# UTILITY
# ========================================
def convert_to_native(obj):
    if isinstance(obj, dict):
        return {k: convert_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native(v) for v in obj]
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    else:
        return obj

def get_model_size_mb(model):
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_bytes + buffer_bytes) / (1024 ** 2)

def measure_inference(model, data_loader, device, n_batches=None):
    model.eval()
    gpu_monitor = GPUMemoryMonitor(device_index=0)

    n_samples = 0
    start = perf_counter()
    with gpu_monitor, torch.no_grad():
        for i, (X, _) in enumerate(data_loader):
            X = X.to(device)
            _ = model(X)
            n_samples += X.size(0)
            if n_batches is not None and i + 1 >= n_batches:
                break
    end = perf_counter()

    total_time = end - start
    return {
        "total_inference_time_s": total_time,
        "avg_inference_time_per_sample_ms": (total_time / n_samples) * 1000 if n_samples else None,
        "n_samples": n_samples,
        "peak_inference_memory_mb": gpu_monitor.peak_mb if device.type == "cuda" else None,
    }

# ========================================
# DATASET
# ========================================
class NpyDataset(Dataset):
    def __init__(self, images_path, labels, transform=None):
        self.images = np.load(images_path)
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = self.images[idx].astype(np.float32) / 255.0
        y = int(self.labels[idx])
        x = torch.tensor(x).permute(2, 0, 1)
        if self.transform:
            x = self.transform(x)
        return x, y

def get_dataloaders(dataset_name, labels, batch_size, val_split=0.2):
    dataset = NpyDataset(
        f'./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_train.npy',
        labels
    )

    indices = np.arange(len(dataset))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_split,
        stratify=labels,      
        random_state=42
    )

    train_ds = Subset(dataset, train_idx)
    val_ds = Subset(dataset, val_idx)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    return train_loader, val_loader


# ========================================
# TRAINING FUNCTIONS
# ========================================

def train_fn(model, X_train_batch, y_train_batch, optimizer, criterion_train):
    model.train()
    optimizer.zero_grad()
    X_train_batch = X_train_batch.to(device)
    y_train_batch = y_train_batch.to(device)
    y_train_pred = model(X_train_batch)
    loss = criterion_train(y_train_pred, y_train_batch)
    loss.backward()
    optimizer.step()
    return loss.item()

def evaluate_fn(model, data_loader, criterion, device):
    model.eval()
    epoch_loss = 0
    with torch.no_grad():
        for X, y in data_loader:
            X = X.to(device)
            y = y.to(device)
            y_pred = model(X)
            loss = criterion(y_pred, y)
            epoch_loss += loss.item()
    return epoch_loss / len(data_loader)


def train_vit(model, train_data_loader, valid_data_loader, optimizer, EPOCHS, criterion_train, criterion):
    best_valid_loss = float("inf")
    early_stop_counter = 0
    patience = 20
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min')
    best_model = copy.deepcopy(model)

    gpu_monitor = GPUMemoryMonitor(device_index=0)
    train_start = perf_counter()

    epochs_run = 0
    with gpu_monitor:
        for epoch in range(EPOCHS):
            train_loss = 0
            for x_batch, y_batch in train_data_loader:
                batch_loss = train_fn(model, x_batch, y_batch, optimizer, criterion_train)
                train_loss += batch_loss

            avg_train_loss = train_loss / len(train_data_loader)
            valid_loss = evaluate_fn(model, valid_data_loader, criterion, device)
            scheduler.step(valid_loss)
            epochs_run = epoch + 1

            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
                best_model = copy.deepcopy(model)
                early_stop_counter = 0
            else:
                early_stop_counter += 1

            print(f"Epoch {epoch + 1}/{EPOCHS} - Train Loss: {avg_train_loss:.4f} - Val Loss: {valid_loss:.4f}", end=' ')
            if early_stop_counter >= patience:
                print(f"\nEarly stopping: nessun miglioramento per {patience} epoch consecutivi.")
                break

    train_end = perf_counter()

    train_time_metrics = {
        "total_training_time_s": train_end - train_start,
        "epochs_run": epochs_run,
        "avg_time_per_epoch_s": (train_end - train_start) / epochs_run if epochs_run else None,
        "peak_training_memory_mb": gpu_monitor.peak_mb if device.type == "cuda" else None,
    }

    return best_model, best_valid_loss, train_time_metrics

# ========================================
# MODELLO
# ========================================
def get_model(config):
    mlp_dim = config["hidden_size"] * config["mlp_mult"]
    model = ViT(
        image_size=config['img_size'],
        patch_size=config['patch_size'],
        num_classes=config['num_classes'],
        dim=config['hidden_size'],
        depth=config['num_layers'],
        heads=config['num_heads'],
        mlp_dim=mlp_dim,
        dropout=config['dropout'],
    ).to(device)
    return model

# ========================================
# HYPEROPT
# ========================================
def fit_and_score(params):
    global best_score, best_model, best_time, best_numparameters, best_metrics

    train_loader, val_loader = get_dataloaders(dataset_name, label_path, params["batch_size"])
    print(params)

    criterion_train = torch.nn.CrossEntropyLoss(label_smoothing=params['label_smoothing'])

    criterion = torch.nn.CrossEntropyLoss()

    model = get_model(params)
    optimizer = torch.optim.Adam(model.parameters(), lr=params['lr'])

    model, score, train_time_metrics = train_vit(model, train_loader, val_loader, optimizer, params["epochs"], criterion_train, criterion)
    inference_metrics = measure_inference(model, val_loader, device)
    model_size_mb = get_model_size_mb(model)

    trial_metrics = {
        **train_time_metrics,
        **inference_metrics,
        "model_size_mb": model_size_mb,
        "n_params": sum(param.numel() for param in model.parameters()),
    }

    if best_score > score:
        best_score = score
        best_model = copy.deepcopy(model)
        best_numparameters = trial_metrics["n_params"]
        best_time = train_time_metrics["total_training_time_s"]
        best_metrics = trial_metrics
        torch.save(best_model.state_dict(), f"model/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_best_model.pth")

    os.makedirs(f"./metrics/{number_of_terms}/{dataset_name}", exist_ok=True)
    with open(f"./metrics/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_trials.jsonl", "a") as f:
        f.write(json.dumps(convert_to_native({"params": params, **trial_metrics})) + "\n")

    return {
        'loss': score,
        'status': STATUS_OK,
        'n_params': trial_metrics["n_params"],
        'time': trial_metrics["total_training_time_s"],
    }

# ========================================
# MAIN
# ========================================
if __name__ == "__main__":
    set_seed(seed)
    current_time = time.strftime("%d.%m.%y-%H.%M", time.localtime())

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--terms", type=str, required=True)

    args = parser.parse_args()

    dataset_name = args.dataset
    number_of_terms = args.terms
    N_TERM  = {"k3": 3, "k5": 5, "k7": 7}[number_of_terms]
    PAD_DIM = {"k3": 1, "k5": 4, "k7": 2}[number_of_terms]
    CELLS   = N_TERM + PAD_DIM 
    patch_size = math.isqrt(CELLS); assert patch_size * patch_size == CELLS

    os.makedirs(f"log/{dataset_name}", exist_ok=True)
    outfile = open(f"log/{dataset_name}/{dataset_name}_{number_of_terms}.log", 'w')
    outfile.write("Starting time: %s\n" % current_time)

    image_path = np.load(f'./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_train.npy', allow_pickle=True)
    label_path = np.load(f'./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_train_y.npy', allow_pickle=True)

    le = LabelEncoder()
    label_path = le.fit_transform(label_path).astype(np.int64)

    path = f"./model/{number_of_terms}/{dataset_name}"
    os.makedirs(path, exist_ok=True)

    space = {
        "img_size": image_path.shape[1],
        "patch_size": patch_size,
        "num_classes": len(np.unique(label_path)),
        "hidden_size": hp.choice("hidden_size", [64, 128, 256]),
        "num_layers": hp.choice("num_layers", [2, 4, 6, 8]),
        "num_heads": hp.choice("num_heads", [2, 4, 8]),
        "mlp_mult": hp.choice("mlp_mult", [2, 3, 4]),
        "dropout": hp.uniform("dropout", 0.0, 0.5),
        "batch_size": hp.choice("batch_size", [16, 32, 64]),
        "lr": hp.loguniform("lr", np.log(1e-5), np.log(1e-3)),
        "epochs": 200,
        'label_smoothing': hp.uniform('label_smoothing', 0.0, 0.1)
    }

    print('Starting model selection...')
    best_score = np.inf
    best_model = None
    best_time = 0
    best_numparameters = 0
    best_metrics = {}

    trials = Trials()
    best = fmin(fit_and_score, space, algo=tpe.suggest, max_evals=20, trials=trials,
                rstate=np.random.default_rng(seed))
    best_params = hyperopt.space_eval(space, best)

    outfile.write("\n\nBest parameters:")
    print(best_params, file=outfile)
    outfile.write("\nModel parameters: %d" % best_numparameters)
    outfile.write('\nBest Time taken: %f' % best_time)
    outfile.write('\nBest metrics: %s' % json.dumps(convert_to_native(best_metrics)))

    best_config = {
        "img_size": image_path.shape[1],
        "patch_size": patch_size,
        "num_classes": len(np.unique(label_path)),
        "hidden_size": [64, 128, 256][best["hidden_size"]],
        "num_layers": [2, 4, 6, 8][best["num_layers"]],
        "num_heads": [2, 4, 8][best["num_heads"]],
        "mlp_mult": [2, 3, 4][best["mlp_mult"]],
        "dropout": best["dropout"],
        "batch_size": [16, 32, 64][best["batch_size"]],
        "lr": best["lr"],
        "epochs": 200,
        "resource_metrics": convert_to_native(best_metrics),
    }

    print("Best config:", best_config)
    os.makedirs(f"./config/{number_of_terms}/{dataset_name}", exist_ok=True)
    with open(f"./config/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_best_config.json", "w") as f:
        json.dump(convert_to_native(best_config), f, indent=4)