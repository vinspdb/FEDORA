import torch
import numpy as np
import pickle
import argparse
import random
from vit_pytorch import ViT
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from captum.attr import IntegratedGradients
from tqdm import tqdm
import json
import math
import os

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def compute_pixel_ig(model, x, target, steps=100):
    baseline = torch.zeros_like(x)
    ig = IntegratedGradients(model)
    attributions, delta = ig.attribute(
        x,
        baselines=baseline,
        target=target,
        n_steps=steps,
        internal_batch_size=10,
        return_convergence_delta=True
    )  # (1, C, H, W)

    pixel_ig = attributions[0].sum(dim=0)  # (H, W)
    
    return pixel_ig.cpu()                # (H, W)


def pixel_ig_per_patch(pixel_ig, patch_size):
    H, W = pixel_ig.shape
    ph, pw = H // patch_size, W // patch_size
    patch_dict = {}
    for i in range(ph):
        for j in range(pw):
            pid = i * pw + j
            patch = pixel_ig[
                i * patch_size:(i + 1) * patch_size,
                j * patch_size:(j + 1) * patch_size
            ]
            patch_dict[pid] = patch.flatten().tolist()
    return patch_dict


class NpyDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        img = torch.tensor(self.x[idx]).permute(2, 0, 1).float() / 255.0
        return img, int(self.y[idx])

if __name__ == "__main__":
    set_seed()
    parser = argparse.ArgumentParser()
    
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_train = np.load(f"./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_train.npy")
    y_train = np.load(f"./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_train_y.npy", allow_pickle=True)
    #y_test = np.load(f"./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_test_y.npy", allow_pickle=True)

    le = LabelEncoder()
    y_train = le.fit_transform(y_train)
    #y_test = le.transform(y_test)

    with open(f"./config/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_best_config.json") as f:
        config = json.load(f)

    model = ViT(
        image_size=config["img_size"],
        patch_size=config["patch_size"],
        num_classes=config["num_classes"],
        dim=config["hidden_size"],
        depth=config["num_layers"],
        heads=config["num_heads"],
        mlp_dim=config["hidden_size"] * config["mlp_mult"]
    ).to(device)
    model.load_state_dict(torch.load(f"./model/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_best_model.pth", map_location=device))
    model.eval()

    loader = DataLoader(NpyDataset(x_train, y_train), batch_size=1, shuffle=False)
    all_images_ig = []

    for idx, (x, y) in enumerate(tqdm(loader, desc="Computing IG")):
        x, y = x.to(device), y.to(device)

        with torch.no_grad():
            pred = model(x).argmax(dim=1).item()

        if y.item() != pred:
            continue

        pixel_ig = compute_pixel_ig(model, x, target=pred, steps=100)  # (H, W)
        patch_dict = pixel_ig_per_patch(pixel_ig, config["patch_size"])

        all_images_ig.append({
            "image_id": idx,
            "true_label": int(y.item()),
            "pred_label": pred,
            "patch_ig": patch_dict
        })

    directory = f"./xai_test/{dataset_name}/"

    if not os.path.exists(directory):
        os.makedirs(directory)
    with open(f"./xai_test/{dataset_name}/{dataset_name}_{N_TERM}_vit_patch_pixel_ig.pkl", "wb") as f:
        pickle.dump(all_images_ig, f)

    print(f"Completed IG computation")