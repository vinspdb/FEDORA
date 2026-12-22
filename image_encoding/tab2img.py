import sys, os, math
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.format import open_memmap

dataset  = sys.argv[1]            # es. 'banknote'
k_name   = sys.argv[2]            # 'k3' | 'k5' | 'k7'

N_TERM  = {"k3": 3, "k5": 5, "k7": 7}[k_name]
PAD_DIM = {"k3": 1, "k5": 4, "k7": 2}[k_name]
CELLS   = N_TERM + PAD_DIM                 
P       = math.isqrt(CELLS); assert P * P == CELLS
BATCH   = 4000

SRC = f"./fuzzified/{dataset}"
OUT = f"./image/{k_name}/{dataset}"
os.makedirs(OUT, exist_ok=True)


import json
from sklearn.preprocessing import LabelEncoder

def fit_label_encoder():
    """Fit su train ∪ test, leggendo solo la colonna target."""
    ys = []
    for split in ("train", "test"):
        path = f"{SRC}/{dataset}_{N_TERM}_mnf_{split}.parquet"
        target = pq.ParquetFile(path).schema_arrow.names[-1]
        ys.append(pq.read_table(path, columns=[target]).column(target).to_pandas().to_numpy())
    le = LabelEncoder().fit(np.concatenate(ys))
    with open(f"{OUT}/{dataset}_classes.json", "w") as f:        # mapping id -> nome classe
        json.dump([str(c) for c in le.classes_], f)
    print(f"Classi: {dict(enumerate(le.classes_))}")
    return le


def to_images(X, F, S):
    """X: (B, F*N_TERM) float -> (B, S*P, S*P, 3) uint8"""
    B = X.shape[0]
    X = np.nan_to_num(X.reshape(B, F, N_TERM), nan=0.0).clip(0.0, 1.0)
    v = (X * (2**24 - 1)).astype(np.uint32)            # float64: stesso risultato dell'originale
    rgb = np.stack([(v >> 16) & 255, (v >> 8) & 255, v & 255], axis=-1).astype(np.uint8)

    out = np.zeros((B, S * S, CELLS, 3), dtype=np.uint8)   # zero pad + patch nere finali
    out[:, :F, :N_TERM] = rgb
    out = out.reshape(B, S, S, P, P, 3)
    return out.transpose(0, 1, 3, 2, 4, 5).reshape(B, S * P, S * P, 3)


def convert(split, le):
    pf = pq.ParquetFile(f"{SRC}/{dataset}_{N_TERM}_mnf_{split}.parquet")
    names = pf.schema_arrow.names
    feat_cols, target = names[:-1], names[-1]
    F = len(feat_cols) // N_TERM
    assert F * N_TERM == len(feat_cols)
    S = math.isqrt(F - 1) + 1                      # lato griglia = ceil(sqrt(F))
    n = pf.metadata.num_rows
    print(f"{split}: {n} rows, {F} features, grid {S}x{S}, image {S*P}x{S*P}x3")

    imgs = open_memmap(f"{OUT}/{dataset}_{N_TERM}_mnf_{split}.npy", mode="w+",
                       dtype=np.uint8, shape=(n, S * P, S * P, 3))
    y = np.empty(n, dtype=np.int8)

    i = 0
    for batch in pf.iter_batches(batch_size=BATCH):
        tbl = pa.Table.from_batches([batch])
        X = tbl.select(feat_cols).to_pandas().to_numpy(dtype=np.float64)
        m = len(X)
        imgs[i:i + m] = to_images(X, F, S)
        y[i:i + m] = le.transform(tbl.column(target).to_pandas().to_numpy())
        i += m
        if (i // BATCH) % 20 == 0:
            print(f"  {i}/{n}")
    imgs.flush()
    np.save(f"{OUT}/{dataset}_{N_TERM}_mnf_{split}_y.npy", y)


le = fit_label_encoder()
convert("train", le)
convert("test", le)