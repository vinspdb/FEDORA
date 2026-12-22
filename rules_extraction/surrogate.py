import json
import numpy as np
import pandas as pd
import skfuzzy as fuzz
import os
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import argparse
import math
from sklearn.preprocessing import LabelEncoder

def infer_term_names_from_ids(term_ids_sorted):
    """
    Supporta casi tipici:
    - {0,1,2,3,4} -> vlow, low, med, high, vhigh
    - {1,2,3}     -> low, med, high
    Altrimenti: t{term_id}
    """
    seven = {0: "vlow", 1: "low", 2: "med", 3: "high", 4: "vhigh", 5: "vhigh2", 6: "vhigh3"}
    five = {0: "vlow", 1: "low", 2: "med", 3: "high", 4: "vhigh"}
    three = {1: "low", 2: "med", 3: "high"}

    term_id_to_name = {}
    s = set(term_ids_sorted)

    if s.issubset(set(seven.keys())):
        for tid in term_ids_sorted:
            term_id_to_name[int(tid)] = seven.get(int(tid), f"t{tid}")
        term_names = [seven[i] for i in sorted(s) if i in seven]
        return term_id_to_name, term_names

    if s.issubset(set(five.keys())):
        for tid in term_ids_sorted:
            term_id_to_name[int(tid)] = five.get(int(tid), f"t{tid}")
        term_names = [five[i] for i in sorted(s) if i in five]
        return term_id_to_name, term_names

    if s.issubset(set(three.keys())):
        for tid in term_ids_sorted:
            term_id_to_name[int(tid)] = three.get(int(tid), f"t{tid}")
        term_names = [three[i] for i in sorted(s) if i in three]
        return term_id_to_name, term_names

    for tid in term_ids_sorted:
        term_id_to_name[int(tid)] = f"t{tid}"
    term_names = [term_id_to_name[int(tid)] for tid in term_ids_sorted]
    return term_id_to_name, term_names


# ----------------------------
# Membership functions per feature (custom)
# ----------------------------
def build_feature_mf_eval(params_row: dict, term_names: list):
    """
    Ritorna una funzione eval_mu(x) -> dict {term_name: mu_value}
    che calcola μ(x) per tutti i termini della feature.
    Usa quantili se presenti, altrimenti fallback.
    """
    min_val = float(params_row.get("min", 0.0))
    max_val = float(params_row.get("max", 1.0))
    if np.isclose(max_val, min_val):
        # feature costante
        def eval_mu(x):
            return {t: 1.0 if float(x) == min_val else 0.0 for t in term_names}
        return eval_mu

    has_q = all(k in params_row for k in ["q10", "q30", "q50", "q70", "q90"]) and not pd.isna(params_row.get("q50", np.nan))
    if has_q:
        q10 = float(params_row["q10"]); q30 = float(params_row["q30"])
        q50 = float(params_row["q50"]); q70 = float(params_row["q70"]); q90 = float(params_row["q90"])
        iqr = max(q70 - q30, 1e-9)
        sigma = float(params_row["sigma"]) if ("sigma" in params_row and not pd.isna(params_row["sigma"])) else (iqr / 2.5)
    else:
        # fallback: quantili sintetici
        q10 = min_val + 0.1 * (max_val - min_val)
        q30 = min_val + 0.3 * (max_val - min_val)
        q50 = min_val + 0.5 * (max_val - min_val)
        q70 = min_val + 0.7 * (max_val - min_val)
        q90 = min_val + 0.9 * (max_val - min_val)
        sigma = max((max_val - min_val) / 10.0, 1e-6)

    # Prepara evaluator per 5 o 3 termini
    term_set = set(term_names)
    
    if term_set.issubset({"vlow", "low", "med", "high", "vhigh"}):
        def eval_mu(x):
            x = float(x)
            out = {}
            if "vlow" in term_set:
                out["vlow"] = float(fuzz.zmf(np.array([x]), a=min_val, b=q10)[0])
            if "low" in term_set:
                out["low"] = float(fuzz.gaussmf(np.array([x]), mean=(q10 + q30) / 2.0, sigma=sigma)[0])
            if "med" in term_set:
                out["med"] = float(fuzz.gaussmf(np.array([x]), mean=q50, sigma=sigma)[0])
            if "high" in term_set:
                out["high"] = float(fuzz.gaussmf(np.array([x]), mean=(q70 + q90) / 2.0, sigma=sigma)[0])
            if "vhigh" in term_set:
                out["vhigh"] = float(fuzz.smf(np.array([x]), a=q90, b=max_val)[0])
            return out
        return eval_mu

    if term_set.issubset({"low", "med", "high"}):
        def eval_mu(x):
            x = float(x)
            out = {}
            # trimf richiede array
            out["low"]  = float(fuzz.trimf(np.array([x]), [min_val, min_val, q50])[0])
            out["med"]  = float(fuzz.trimf(np.array([x]), [q10, q50, q90])[0])
            out["high"] = float(fuzz.trimf(np.array([x]), [q50, max_val, max_val])[0])
            return {k: out[k] for k in out if k in term_set}
        return eval_mu

    # fallback generico: gaussiane equispaziate
    centers = np.linspace(min_val, max_val, num=len(term_names))
    def eval_mu(x):
        x = float(x)
        return {
            t: float(fuzz.gaussmf(np.array([x]), mean=float(c), sigma=sigma)[0])
            for t, c in zip(term_names, centers)
        }
    return eval_mu


# ----------------------------
# Motore fuzzy custom
# ----------------------------
class CustomFuzzySurrogate:
    def __init__(self, json_path: str, params_csv: str = None):
        with open(json_path, "r", encoding="utf-8") as f:
            self.rules_json = json.load(f)

        self.params_df = None
        if params_csv is not None:
            self.params_df = pd.read_csv(params_csv)
            self.params_df["feature"] = pd.factorize(self.params_df["feature"])[0]
            self.params_df["feature"] = self.params_df["feature"].astype(str)
            

        # Classe di fallback: viene impostata dal main usando il training set del fold.
        self.default_class = None

        # cache per threshold
        self._compiled = {}

    def _get_params(self, feature_key: str):
        """
        feature_key: chiave della variabile nel JSON (es "0", "1", "sepal_length"...)
        """
        if self.params_df is None:
            return {"min": 0.0, "max": 1.0}

        fk = str(feature_key)
        row = self.params_df[self.params_df["feature"] == fk]
        if len(row) == 0:
            return {"min": 0.0, "max": 1.0}
        return row.iloc[0].to_dict()

    def compile_threshold(self, threshold_key: str):
        """
        Precompila:
        - class_ids
        - var_ids
        - term mapping
        - mf evaluators per variabile
        - struttura regole ottimizzata
        """
        if threshold_key in self._compiled:
            return

        if threshold_key not in self.rules_json:
            raise KeyError(f"Threshold '{threshold_key}' non trovato. Disponibili: {list(self.rules_json.keys())}")

        block = self.rules_json[threshold_key]

        class_ids = sorted([int(c) for c in block.keys()])
        var_ids = sorted({str(v) for c in block for v in block[c].keys()})
        term_ids = sorted({int(tid) for c in block for v in block[c] for tid, _score in block[c][v]})

        term_id_to_name, term_names = infer_term_names_from_ids(term_ids)

        # membership evaluators per variabile
        mf_eval = {}
        for v in var_ids:
            params = self._get_params(v)
            mf_eval[v] = build_feature_mf_eval(params, term_names)

        # Regole compilate: per ogni classe, lista di (var -> [term_names])
        compiled_rules = {}
        for c in class_ids:
            cstr = str(c)
            per_var = {}
            for v in var_ids:
                activated = block.get(cstr, {}).get(v, [])
                if not activated:
                    continue
                # lista termini (nomi) per OR
                per_var[v] = [term_id_to_name[int(term_id)] for term_id, _score in activated]
            compiled_rules[c] = per_var

        self._compiled[threshold_key] = {
            "class_ids": class_ids,
            "var_ids": var_ids,
            "term_id_to_name": term_id_to_name,
            "term_names": term_names,
            "mf_eval": mf_eval,
            "rules": compiled_rules,
        }

    @staticmethod
    def _OR(values):
        return float(np.max(values)) if len(values) else 0.0

    @staticmethod
    def _AND(values):
        return float(np.min(values)) if len(values) else 0.0

    def set_default_class(self, class_id: int):
        """Imposta la classe di fallback (ID numerico codificato)."""
        self.default_class = int(class_id)

    def _select_prediction(self, class_scores: dict):
        """
        Seleziona la classe con firing strength massimo.
        Se tutti i firing strength sono zero, usa la classe più frequente
        nel training set, impostata tramite set_default_class().
        """
        if not class_scores:
            raise ValueError("Il sistema fuzzy non contiene classi da predire.")

        max_firing = max(float(score) for score in class_scores.values())

        if max_firing <= 0.0:
            if self.default_class is None:
                raise RuntimeError(
                    "Nessuna regola si è attivata, ma la classe di default non è stata impostata. "
                    "Calcolare la classe più frequente sul training set e chiamare "
                    "model.set_default_class(default_class)."
                )
            if self.default_class not in class_scores:
                raise ValueError(
                    f"La classe di default {self.default_class} non è presente tra le classi "
                    f"del sistema fuzzy: {list(class_scores.keys())}. Verificare che la codifica "
                    "delle etichette coincida con gli ID di classe nel JSON delle regole."
                )
            return self.default_class

        return max(class_scores, key=class_scores.get)

    def predict_one(self, x: dict, threshold_key: str):
        """
        x: dict {var_id: value} con le stesse chiavi del JSON (es "0","1","2","3")
        Ritorna: (pred_class, class_scores_dict)
        """
        self.compile_threshold(threshold_key)
        comp = self._compiled[threshold_key]

        mf_eval = comp["mf_eval"]
        rules = comp["rules"]
        class_ids = comp["class_ids"]

        mu = {}
        for v in comp["var_ids"]:
            if v not in x:
                mu[v] = {}
                continue
            mu[v] = mf_eval[v](x[v])  # dict term->mu

        class_scores = {}
        for c in class_ids:
            per_var = rules.get(c, {})
            var_scores = []
            for v, term_list in per_var.items():
                mus = [mu.get(v, {}).get(t, 0.0) for t in term_list]
                var_scores.append(self._OR(mus))
            firing = self._AND(var_scores) if len(var_scores) else 0.0
            class_scores[c] = firing

        pred = self._select_prediction(class_scores)
        return pred, class_scores

    def predict_many(self, X: pd.DataFrame, threshold_key: str, columns_as_var_ids=True):
        """
        X: DataFrame con colonne in ordine variabili o con nomi coerenti.
        columns_as_var_ids:
          - True: usa X.columns come var_id (es "0","1"...)
          - False: usa var_ids compilati e assume X è allineato per posizione
        """
        self.compile_threshold(threshold_key)
        comp = self._compiled[threshold_key]
        var_ids = comp["var_ids"]

        preds = []
        scores = []

        if columns_as_var_ids:
            for _, row in X.iterrows():
                x = {str(k): row[k] for k in X.columns}
                p, s = self.predict_one(x, threshold_key)
                preds.append(p)
                scores.append(s)
        else:
            for _, row in X.iterrows():
                x = {var_ids[i]: row.iloc[i] for i in range(min(len(var_ids), len(row)))}
                p, s = self.predict_one(x, threshold_key)
                preds.append(p)
                scores.append(s)

        return np.array(preds), scores


    def describe_system(self, threshold_key: str) -> dict:
        """
        Ritorna una descrizione completa e serializzabile del sistema fuzzy.
        """
        self.compile_threshold(threshold_key)
        comp = self._compiled[threshold_key]

        description = {
            "threshold": threshold_key,
            "classes": comp["class_ids"],
            "variables": comp["var_ids"],
            "terms": comp["term_names"],
            "rules_structure": {},
        }

        for c, per_var in comp["rules"].items():
            description["rules_structure"][c] = {
                v: terms[:] for v, terms in per_var.items()
            }

        return description
    

    def firing_for_class(self, x: dict, threshold_key: str, class_id: int):
        """
        Calcola in dettaglio:
        - mu per termini usati (solo quelli nella regola)
        - OR per variabile
        - AND finale (firing strength) della regola di quella classe
        """
        self.compile_threshold(threshold_key)
        comp = self._compiled[threshold_key]

        mf_eval = comp["mf_eval"]
        rules = comp["rules"]

        per_var_rule = rules.get(class_id, {})
        var_details = {}
        var_scores = []

        for v, terms in per_var_rule.items():
            # fuzzifica solo se presente input
            if v not in x:
                term_mus = {t: 0.0 for t in terms}
            else:
                mu_all_terms = mf_eval[v](x[v])  # dict term->mu
                term_mus = {t: float(mu_all_terms.get(t, 0.0)) for t in terms}

            or_value = float(np.max(list(term_mus.values()))) if term_mus else 0.0
            var_details[v] = {"terms_mu": term_mus, "OR": or_value}
            var_scores.append(or_value)

        and_value = float(np.min(var_scores)) if var_scores else 0.0
        return and_value, var_details

    def diagnose_dataset(
        self,
        X: pd.DataFrame,
        threshold_key: str,
        columns_as_var_ids: bool = True,
        keep_term_mus: bool = True,
        long_format: bool = True,
    ) -> pd.DataFrame:
        """
        Diagnosi COMPLETA su dataset.

        Output (long_format=True):
        una riga per (sample, class, variable) con:
          - OR_var
          - AND_firing (ripetuto per tutte le variabili della classe)
          - (opzionale) termini usati e le loro mu

        Se long_format=False:
          una riga per (sample, class) con firing e (opzionale) dict dettagli in colonna.
        """
        self.compile_threshold(threshold_key)
        comp = self._compiled[threshold_key]

        class_ids = comp["class_ids"]
        var_ids = comp["var_ids"]
        rules = comp["rules"]
        mf_eval = comp["mf_eval"]

        def row_to_x(row):
            if columns_as_var_ids:
                return {str(c): row[c] for c in X.columns}
            else:
                return {var_ids[i]: row.iloc[i] for i in range(min(len(var_ids), len(row)))}

        records = []

        for i, row in X.iterrows():
            x = row_to_x(row)

            # pre-fuzzificazione completa per efficienza:
            # calcolo mu(term) per ogni variabile una sola volta
            mu_cache = {}
            for v in var_ids:
                if v in x:
                    mu_cache[v] = mf_eval[v](x[v])
                else:
                    mu_cache[v] = {}

            # firing per classe
            firing_by_class = {}
            details_by_class = {}

            for c in class_ids:
                per_var_rule = rules.get(c, {})
                var_scores = []
                var_details = {}

                for v, terms in per_var_rule.items():
                    term_mus = {t: float(mu_cache.get(v, {}).get(t, 0.0)) for t in terms}
                    or_value = float(np.max(list(term_mus.values()))) if term_mus else 0.0
                    var_scores.append(or_value)

                    if keep_term_mus:
                        var_details[v] = {"OR": or_value, "terms_mu": term_mus}
                    else:
                        var_details[v] = {"OR": or_value}

                and_value = float(np.min(var_scores)) if len(var_scores) else 0.0
                firing_by_class[c] = and_value
                details_by_class[c] = var_details

            pred = self._select_prediction(firing_by_class)

            if long_format:
                # una riga per sample-class-variable
                for c in class_ids:
                    per_var_rule = rules.get(c, {})
                    if not per_var_rule:
                        # classe senza condizioni
                        records.append({
                            "sample_id": i,
                            "threshold": threshold_key,
                            "class": c,
                            "variable": None,
                            "OR_var": np.nan,
                            "AND_firing": firing_by_class[c],
                            "prediction": pred,
                            "is_winner": (c == pred),
                            "terms_mu": None if keep_term_mus else None,
                        })
                        continue

                    for v, info in details_by_class[c].items():
                        rec = {
                            "sample_id": i,
                            "threshold": threshold_key,
                            "class": c,
                            "variable": v,
                            "OR_var": info["OR"],
                            "AND_firing": firing_by_class[c],
                            "prediction": pred,
                            "is_winner": (c == pred),
                        }
                        if keep_term_mus:
                            rec["terms_mu"] = info.get("terms_mu", {})
                        records.append(rec)
            else:
                # una riga per sample-class (meno righe, ma dettagli in dict)
                for c in class_ids:
                    records.append({
                        "sample_id": i,
                        "threshold": threshold_key,
                        "class": c,
                        "firing": firing_by_class[c],
                        "prediction": pred,
                        "is_winner": (c == pred),
                        "details": details_by_class[c] if keep_term_mus else None,
                    })

        return pd.DataFrame.from_records(records)


    def diagnose_one(self, x: dict, threshold_key: str):
        """
        Diagnosi completa per 1 istanza:
        Ritorna dict con firing per classe e dettagli per variabile/termini.
        """
        self.compile_threshold(threshold_key)
        comp = self._compiled[threshold_key]

        mf_eval = comp["mf_eval"]
        rules = comp["rules"]
        class_ids = comp["class_ids"]
        var_ids = comp["var_ids"]

        # fuzzificazione: cache mu per tutte le variabili
        mu_cache = {}
        for v in var_ids:
            if v in x:
                mu_cache[v] = mf_eval[v](x[v])  # dict term->mu
            else:
                mu_cache[v] = {}

        per_class = {}
        for c in class_ids:
            per_var_rule = rules.get(c, {})
            var_details = {}
            var_scores = []

            for v, terms in per_var_rule.items():
                term_mus = {t: float(mu_cache.get(v, {}).get(t, 0.0)) for t in terms}
                or_value = float(np.max(list(term_mus.values()))) if term_mus else 0.0

                var_details[v] = {
                    "OR": or_value,
                    "terms_mu": term_mus,
                }
                var_scores.append(or_value)

            and_value = float(np.min(var_scores)) if var_scores else 0.0

            # bottleneck = variabile col minimo OR
            bottleneck = None
            if var_details:
                bottleneck = min(var_details.keys(), key=lambda vv: var_details[vv]["OR"])

            per_class[c] = {
                "firing_AND": and_value,
                "bottleneck_var": bottleneck,
                "per_variable": var_details,
            }

        firing_by_class = {
            class_id: info["firing_AND"]
            for class_id, info in per_class.items()
        }
        pred = self._select_prediction(firing_by_class)
        return {
            "threshold": threshold_key,
            "input": x,
            "prediction": pred,
            "per_class": per_class,
        }

    def diagnose_one_pretty(self, x: dict, threshold_key: str, decimals: int = 3, only_top_k=None):
        """
        Stampa diagnosi leggibile.
        only_top_k: se vuoi mostrare solo le k classi con firing più alto.
        """
        diag = self.diagnose_one(x, threshold_key)
        per_class = diag["per_class"]

        # ordina classi per firing decrescente
        ordered = sorted(per_class.items(), key=lambda kv: kv[1]["firing_AND"], reverse=True)
        if only_top_k is not None:
            ordered = ordered[:int(only_top_k)]

        print(f"Threshold: {diag['threshold']}")
        print(f"Input: {diag['input']}")
        print(f"Prediction: {diag['prediction']}\n")

        for c, info in ordered:
            firing = info["firing_AND"]
            bottleneck = info["bottleneck_var"]
            print(f"=== Class {c} | firing(AND)={firing:.{decimals}f} | bottleneck={bottleneck} ===")

            # per variabile: OR + termini
            for v, vinfo in info["per_variable"].items():
                print(f"  Var {v} | OR={vinfo['OR']:.{decimals}f}")
                # ordina termini per mu decrescente
                terms_sorted = sorted(vinfo["terms_mu"].items(), key=lambda kv: kv[1], reverse=True)
                for t, mu in terms_sorted:
                    print(f"    - {t}: mu={mu:.{decimals}f}")
            print()
            
def fidelity_score(y_pred_blackbox, y_pred_surrogate):
        """
        Computes fidelity between a black-box model and a surrogate model.

        Parameters
        ----------
        y_pred_blackbox : array-like, shape (n_samples,)
            Predicted class labels from the original model (e.g., DNN or ViT).
        y_pred_surrogate : array-like, shape (n_samples,)
            Predicted class labels from the surrogate (e.g., fuzzy rule-based model).

        Returns
        -------
        fidelity : float
            Fidelity score in [0, 1].
        """
        #y_pred_blackbox = np.asarray(y_pred_blackbox)
        #y_pred_surrogate = np.asarray(y_pred_surrogate)

        assert y_pred_blackbox.shape == y_pred_surrogate.shape, \
            "Prediction arrays must have the same shape"

        return np.mean(y_pred_blackbox == y_pred_surrogate)
            



# ----------------------------
# Esempio uso
# ----------------------------
if __name__ == "__main__":
    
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
    
    json_path = f"xai_active_patch/{dataset_name}/{dataset_name}_{N_TERM}_vit_patch_pixel_active.json"
    params_csv = f"fuzzy_params/{dataset_name}_fuzzy_params.csv"

    model = CustomFuzzySurrogate(json_path, params_csv=params_csv)
    
    df_train = pd.read_csv(f'dataset/{dataset_name}/fold_train.csv', sep=',')
    df_test = pd.read_csv(f'dataset/{dataset_name}/fold_test.csv', sep=',')

    X_train = df_train.iloc[:, 0:-1]
    y_train = df_train.iloc[:, -1].copy()
    y_train.name = 'target'  # rinominiamo la colonna target per il CSV finale

    X_test = df_test.iloc[:, 0:-1]
    y_test = df_test.iloc[:, -1].copy()
    y_test.name = 'target'  # rinominiamo la colonna target per il CSV finale

    # FIX: rinomina le colonne con gli indici posizionali usati nel JSON/CSV dei parametri
    X_train.columns = [str(i) for i in range(X_train.shape[1])]
    X_test.columns = [str(i) for i in range(X_test.shape[1])]

    import numpy
    y = [list(set(y_train))+list(set(y_test))]
    y = [x for sublist in y for x in sublist]  
    le = LabelEncoder()
    le.fit(y)
    y_train = le.transform(y_train)
    y_test = le.transform(y_test)

    default_class = int(pd.Series(y_train).mode().iloc[0])
    model.set_default_class(default_class)
    print(f"Default class: {default_class}")
    
    for thr in ['0.25', '0.5', '0.75']:
        print(f"\n--- Threshold {thr} ---")
        preds, class_scores = model.predict_many(X_test, threshold_key=thr)

        fallback_count = sum(
            1 for scores in class_scores
            if scores and max(scores.values()) <= 0.0
        )

        cm = confusion_matrix(y_test, y_pred=preds)
        report = classification_report(y_test, y_pred=preds, digits=3)

        print("Confusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(report)