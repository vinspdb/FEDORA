import pickle
import numpy as np
import json
from collections import defaultdict
import math
import argparse
import os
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

with open(f"xai_test/{dataset_name}/{dataset_name}_{N_TERM}_vit_patch_pixel_ig.pkl", "rb") as f:
    all_images_ig = pickle.load(f)

# -------------------------
# Accumula IG normalizzati per-immagine per classe e per patch
# -------------------------
class_patch_accum = defaultdict(lambda: defaultdict(list))

for img in all_images_ig:
    cls = img["true_label"]
    all_ig_vals = np.concatenate([
        np.clip(np.array(pix), 0, None) for pix in img["patch_ig"].values()
    ])
    max_val = all_ig_vals.max() if all_ig_vals.max() > 0 else 1.0
    for pid, pix in img["patch_ig"].items():
        pix_norm = np.clip(np.array(pix), 0, None) / max_val
        class_patch_accum[cls][int(pid)].append(pix_norm)

# -------------------------
# Media per classe/patch
# -------------------------
class_patch_mean = {}
for cls, patches in class_patch_accum.items():
    class_patch_mean[cls] = {}
    for pid, pix_list in patches.items():
        class_patch_mean[cls][pid] = np.stack(pix_list).mean(axis=0)

# -------------------------
# Selezione pixel rilevanti con soglia (per aggregato per classe)
# -------------------------
def extract_active_pixels(patch_dict, tau):
    all_vals = np.concatenate([pix for pix in patch_dict.values()])
    max_val = all_vals.max() if all_vals.max() > 0 else 1.0
    out = {}
    for pid, pix in patch_dict.items():
        pix_norm = pix / max_val
        sel = [[i, float(v)] for i, v in enumerate(pix_norm) if v >= tau]
        if sel:
            out[str(pid)] = sel
    return out

taus = [0.25, 0.5, 0.75]

# -------------------------
# Export JSON aggregato per classe
# -------------------------
json_class = {}
for tau in taus:
    json_class[str(tau)] = {}
    for cls in class_patch_mean:
        json_class[str(tau)][str(cls)] = extract_active_pixels(
            class_patch_mean[cls], tau
        )
directory = f"xai_active_patch/{dataset_name}/"

if not os.path.exists(directory):
        os.makedirs(directory)
with open(f"xai_active_patch/{dataset_name}/{dataset_name}_{N_TERM}_vit_patch_pixel_active.json", "w") as f:
    json.dump(json_class, f, indent=2)