import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import skfuzzy as fuzz
import pyarrow as pa
import pyarrow.parquet as pq

LABELS = {
    3: ["low", "med", "high"],
    5: ["very_low", "low", "med", "high", "very_high"],
    7: ["very_low", "low", "med_low", "med", "med_high", "high", "very_high"],
}


# ---------------- I/O ----------------
def resolve_dataset_dir(name: str, base_dir: Path) -> Path:
    """Accetta un percorso diretto oppure il nome del dataset dentro base_dir."""
    for p in (Path(name).expanduser(), base_dir.expanduser() / name):
        if p.is_dir():
            return p
    raise FileNotFoundError(f"Cartella dataset '{name}' non trovata (base-dir: {base_dir})")


def find_split(ds_dir: Path, split: str) -> Path:
    for ext in ("csv", "parquet"):
        p = ds_dir / f"fold_{split}.{ext}"
        if p.is_file():
            return p
    raise FileNotFoundError(f"fold_{split}.csv/.parquet non trovato in {ds_dir}")

def export_params_csv(X_train: pd.DataFrame, path: Path):
    """Scrive il CSV dei parametri nel formato letto da CustomFuzzySurrogate."""
    rows = []
    for col in X_train.columns:
        v = X_train[col].to_numpy(dtype=np.float64)
        v = v[~np.isnan(v)]
        if v.size == 0:
            rows.append(dict(feature=col, min=0.0, max=0.0, q10=np.nan, q30=np.nan,
                             q50=np.nan, q70=np.nan, q90=np.nan, sigma=np.nan))
            continue
        q10, q30, q50, q70, q90 = np.percentile(v, [10, 30, 50, 70, 90])
        rows.append(dict(feature=col, min=float(v.min()), max=float(v.max()),
                         q10=q10, q30=q30, q50=q50, q70=q70, q90=q90,
                         sigma=max(q70 - q30, 1e-9) / 2.5))   # stessa formula del surrogato
    pd.DataFrame(rows).to_csv(path, index=False)


def read_table(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, sep=",")


def split_xy(df: pd.DataFrame, label_col: str):
    if label_col not in df.columns:
        raise KeyError(f"Colonna label '{label_col}' non presente. "
                       f"Colonne disponibili: {list(df.columns)[:10]}...")
    y = df[label_col].copy().rename("target")
    X = df.drop(columns=[label_col]).apply(pd.to_numeric, errors="coerce").astype(np.float32)
    return X, y


# ---------------- fuzzificazione ----------------
def compute_params(values, n_mf, gamma=0.05):
    values = values[~np.isnan(values)]
    if values.size == 0:
        return None
    mn, mx = float(values.min()), float(values.max())
    if np.isclose(mx, mn):
        return dict(const=True, mn=mn)

    eps = max(gamma * (mx - mn), 1e-9)
    m = n_mf - 2                       # numero di MF gaussiane centrali

    pcts = np.linspace(20, 80, m) if m >= 2 else np.array([20.0, 80.0])
    B = np.percentile(values, pcts).astype(np.float64)

    B[0] = max(B[0], mn + eps)
    B[-1] = min(B[-1], mx - eps)
    for i in range(1, len(B)):
        B[i] = max(B[i], B[i - 1] + eps)
    if B[-1] > mx - eps:
        B = np.linspace(mn + eps, mx - eps, len(B))

    centers = B.copy() if m >= 2 else np.array([(B[0] + B[-1]) / 2])

    if m == 1:
        gaps = np.array([B[1] - B[0]])
    else:
        d = np.diff(centers)
        gaps = np.empty(m)
        gaps[0], gaps[-1] = d[0], d[-1]
        gaps[1:-1] = (d[:-1] + d[1:]) / 2
    sigmas = np.maximum(gaps / 2.5, 1e-6)

    return dict(const=False, mn=mn, mx=mx, z_end=float(B[0]), s_start=float(B[-1]),
                centers=centers, sigmas=sigmas)


class FuzzyTransformer:
    def __init__(self, n_mf: int, gamma: float = 0.05, chunk: int = 20_000):
        self.n_mf, self.gamma, self.chunk = n_mf, gamma, chunk
        self.suffixes = LABELS[n_mf]
        self.columns = None
        self.params = None

    # ----- fit -----
    def fit(self, X: pd.DataFrame):
        self.columns = list(X.columns)
        self.params = {c: compute_params(X[c].to_numpy(), self.n_mf, self.gamma)
                       for c in self.columns}
        return self

    # ----- salvataggio / caricamento dei parametri -----
    def save(self, path: Path):
        """Salva i parametri del fit (fuzzyparams) in JSON."""
        def to_py(p):
            if p is None:
                return None
            return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()}

        payload = dict(n_mf=self.n_mf, gamma=self.gamma, columns=self.columns,
                       params={c: to_py(self.params[c]) for c in self.columns})
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: Path, chunk: int = 20_000):
        """Ricostruisce un transformer già fittato da un JSON salvato con save()."""
        with open(path) as f:
            d = json.load(f)
        ft = cls(d["n_mf"], gamma=d["gamma"], chunk=chunk)
        ft.columns = d["columns"]
        ft.params = {}
        for c, p in d["params"].items():
            if p is not None and not p["const"]:
                p["centers"] = np.array(p["centers"])
                p["sigmas"] = np.array(p["sigmas"])
            ft.params[c] = p
        return ft

    # ----- transform -----
    def transform_block(self, block: pd.DataFrame):
        k = self.n_mf
        out = np.empty((len(block), len(self.columns) * k), dtype=np.float32)
        names = []
        for j, col in enumerate(self.columns):
            v = block[col].to_numpy(dtype=np.float64)
            p = self.params[col]
            base = j * k
            if p is None:                                   # colonna tutta NaN nel train
                out[:, base:base + k] = np.nan
            elif p["const"]:
                out[:, base:base + k] = (v == p["mn"]).astype(np.float32)[:, None]
            else:
                out[:, base] = fuzz.zmf(v, p["mn"], p["z_end"])
                for i, (c, s) in enumerate(zip(p["centers"], p["sigmas"])):
                    out[:, base + 1 + i] = fuzz.gaussmf(v, c, s)
                out[:, base + k - 1] = fuzz.smf(v, p["s_start"], p["mx"])
                nan_mask = np.isnan(v)                       # le MF di skfuzzy non propagano i NaN
                if nan_mask.any():
                    out[nan_mask, base:base + k] = np.nan
            names += [f"{col}_{s}" for s in self.suffixes]
        return out, names

    def transform_to_parquet(self, X: pd.DataFrame, y: pd.Series, path: Path):
        writer = None
        try:
            for start in range(0, len(X), self.chunk):
                blk = X.iloc[start:start + self.chunk]
                arr, names = self.transform_block(blk)
                frame = pd.DataFrame(arr, columns=names)
                frame["target"] = y.iloc[start:start + self.chunk].to_numpy()
                table = pa.Table.from_pandas(frame, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(path, table.schema)
                writer.write_table(table)
                print(f"[{path.name}] {start + len(blk)}/{len(X)}")
        finally:
            if writer is not None:
                writer.close()


# ---------------- CLI ----------------
def parse_args():
    ap = argparse.ArgumentParser(
        description="Fuzzifica un dataset (cartella con fold_train / fold_test) "
                    "con MF zmf / gaussiane / smf. Fit sul train, transform su train e test.")
    ap.add_argument("dataset",
                    help="nome della cartella del dataset (cercata in --base-dir) oppure suo percorso")
    ap.add_argument("-l", "--label", default=None,
                    help="nome della colonna label (default: ultima colonna)")
    ap.add_argument("-n", "--n-mfs", type=int, nargs="+", default=[3, 5, 7], choices=sorted(LABELS),
                    help="numero di MF da generare (default: 3 5 7)")
    ap.add_argument("-b", "--base-dir", type=Path,
                    default=Path.home() / "Documenti/fedora_github/dataset",
                    help="cartella che contiene i dataset (default: ~/Documenti/fedora_github/dataset)")
    ap.add_argument("-o", "--out-dir", type=Path, default=None,
                    help="cartella di output (default: la cartella del dataset)")
    ap.add_argument("--gamma", type=float, default=0.05,
                    help="margine minimo tra i punti di ancoraggio, come frazione del range (default: 0.05)")
    ap.add_argument("--chunk", type=int, default=20_000,
                    help="righe per blocco in scrittura (default: 20000)")
    ap.add_argument("--params-dir", type=Path, default=Path("fuzzy_params"),
                    help="cartella del CSV dei parametri per il surrogato (default: fuzzy_params)")
    return ap.parse_args()


def main():
    args = parse_args()
    ds_dir = resolve_dataset_dir(args.dataset, args.base_dir)
    train_path, test_path = find_split(ds_dir, "train"), find_split(ds_dir, "test")

    df_train, df_test = read_table(train_path), read_table(test_path)
    label_col = args.label or df_train.columns[-1]
    print(f"Dataset: {ds_dir} | label: '{label_col}' | MF: {args.n_mfs}")

    X_train, y_train = split_xy(df_train, label_col)
    X_test, y_test = split_xy(df_test, label_col)
    del df_train, df_test

    missing = set(X_train.columns) - set(X_test.columns)
    if missing:
        raise ValueError(f"Nel test mancano {len(missing)} colonne presenti nel train, es.: {list(missing)[:5]}")
    X_test = X_test[X_train.columns]          # stesso ordine delle colonne del train

    out_dir = args.out_dir or ds_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    name = ds_dir.name

    for n_mf in args.n_mfs:
        ft = FuzzyTransformer(n_mf, gamma=args.gamma, chunk=args.chunk).fit(X_train)   # fit SOLO sul train
        ft.transform_to_parquet(X_train, y_train, out_dir / f"{name}_{n_mf}_mnf_train.parquet")
        ft.transform_to_parquet(X_test, y_test, out_dir / f"{name}_{n_mf}_mnf_test.parquet")

    args.params_dir.mkdir(parents=True, exist_ok=True)
    export_params_csv(X_train, args.params_dir / f"{name}_fuzzy_params.csv")

if __name__ == "__main__":
    main()