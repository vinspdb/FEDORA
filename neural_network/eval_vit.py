import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import numpy as np
from vit_pytorch import ViT
import random
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score, f1_score
from sklearn.preprocessing import label_binarize
import math
import argparse

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using CUDA
    np.random.seed(seed)
    random.seed(seed)
# ------------------------
# Dataset personalizzato per .npy
# ------------------------
class NpyDataset(Dataset):
    def __init__(self, images_path, labels_path, transform=None):
        self.images = np.load(images_path)  # shape: (N, H, W, C)
        self.labels = labels_path  # shape: (N,)
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        x = self.images[idx].astype(np.float32) / 255.0  # normalizzazione 0-1
        y = int(self.labels[idx])
        x = torch.tensor(x).permute(2, 0, 1)  # HWC -> CHW
        if self.transform:
            x = self.transform(x)
        return x, y


if __name__ == "__main__":
    set_seed(42)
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

    print(f"******************{dataset_name}*******************")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    import json

    with open(f'./config/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_best_config.json') as f:
        config = json.load(f)
        print(config)

    dataset_name = args.dataset
    image_path_train = np.load(f'./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_train.npy', allow_pickle=True)
    label_path_train = np.load(f'./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_train_y.npy', allow_pickle=True)
    image_path_test = np.load(f'./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_test.npy', allow_pickle=True)
    label_path_test = np.load(f'./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_test_y.npy', allow_pickle=True)

    from sklearn.preprocessing import LabelEncoder

    le = LabelEncoder()
    label_path_train = le.fit_transform(label_path_train)
    label_path_test = le.transform(label_path_test)

    dataset = NpyDataset(f'./image/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_mnf_test.npy', label_path_test)
    test_loader = DataLoader(dataset, batch_size=1, shuffle=False)
    test_model = ViT(
        image_size = config['img_size'],
        patch_size = config['patch_size'],
        num_classes = config['num_classes'],
        dim = config['hidden_size'],
        depth = config['num_layers'],
        heads = config['num_heads'],
        mlp_dim = config["hidden_size"] * config["mlp_mult"],
        dropout = config['dropout']
    ).to(device)

    test_model.load_state_dict(torch.load(f'./model/{number_of_terms}/{dataset_name}/{dataset_name}_{N_TERM}_best_model.pth'))
    test_model = test_model.to(device)

    test_model.eval()

    all_targets = []
    all_predictions = []
    pred_prob = []

    with torch.no_grad():
        for x,y in test_loader:
            x, y = x.to(device), y.to(device)
            output = test_model(x)
            probs = F.softmax(output, dim=1)
            pred_prob.append(probs.cpu())
            predicted = output.argmax(dim=1)
            all_targets.extend(y.to('cpu').numpy())
            all_predictions.extend(predicted.to('cpu').numpy())
    all_targets = [int(x) for x in all_targets]
    all_predictions = [int(x) for x in all_predictions]

    pred_prob = torch.cat(pred_prob, dim=0).numpy()

    report = classification_report(all_targets, all_predictions, output_dict=False, digits=3)
    f1_score_metric = f1_score(all_targets, all_predictions, average='macro')
    print(report)

    # ------------------------
    # AUROC e AUPRC
    # ------------------------
    n_classes = pred_prob.shape[1]

    try:
        if n_classes == 2:
            # Caso binario: si usa la probabilita' della classe positiva (indice 1)
            auroc = roc_auc_score(all_targets, pred_prob[:, 1])
            auprc = average_precision_score(all_targets, pred_prob[:, 1])
        else:
            # Caso multiclasse: one-vs-rest, media macro
            y_true_bin = label_binarize(all_targets, classes=list(range(n_classes)))
            auroc = roc_auc_score(y_true_bin, pred_prob, average='macro', multi_class='ovr')
            auprc = average_precision_score(y_true_bin, pred_prob, average='macro')

        print(f"AUROC: {auroc:.3f}")
        print(f"AUPRC: {auprc:.3f}")

    except ValueError as e:
        print(f"AUROC/AUPRC: {e}")