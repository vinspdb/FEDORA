<table border="0">
  <tr>
    <td valign="middle" width="200">
<img width="800" height="800" alt="image" src="https://github.com/user-attachments/assets/396bff65-d6a9-49d8-84a5-189950a9db15" />
    </td>
    <td align="right" valign="middle">
      <h1>FEDORA: Fuzzy logic EnhanceD visiOn tRAnsformer</h1>
    </td>
  </tr>
</table>

**The repository contains code referred to the work:**

*Vincenzo Pasquadibisceglie, Gianluca Zaza*

[*FEDORA: Fuzzy logic EnhanceD visiOn tRAnsformer*](https://doi.org/10.1016/j.eswa.2026.135558)

<img width="1352" height="444" alt="flint_pipeline" src="https://github.com/user-attachments/assets/03c75688-22e7-458a-ac9a-f47d4426ca15" />

Please cite our work if you find it useful for your research and work.

```
@article{PASQUADIBISCEGLIE2026135558,
title = {FEDORA: Fuzzy logic EnhanceD visiOn tRAnsformer},
journal = {Expert Systems with Applications},
pages = {135558},
year = {2026},
issn = {0957-4174},
doi = {https://doi.org/10.1016/j.eswa.2026.135558},
url = {https://www.sciencedirect.com/science/article/pii/S0957417426044593},
author = {Vincenzo Pasquadibisceglie and Gianluca Zaza},
keywords = {eXplainable Artificial Intelligence, Fuzzy Logic, Vision Transformers},
abstract = {Achieving high predictive performance while maintaining model transparency remains a central challenge in explainable artificial intelligence, particularly for tabular data. While deep learning models often provide strong accuracy, they typically sacrifice interpretability. Conversely, fuzzy systems offer human–readable reasoning but struggle to scale in high-dimensional settings. To bridge this gap, we propose FEDORA, a novel approach that integrates fuzzy representations with Vision Transformers for interpretable tabular learning. FEDORAfirst converts input features into fuzzy linguistic representations and encodes them as structured multi–patch images suitable for processing by a Vision Transformer. To enhance interpretability, pixel–level feature contributions are estimated via Integrated Gradients, enabling the extraction of compact fuzzy IF–THEN rules for each prediction. A surrogate model is then derived from the class–level attribution profiles to approximate the global behavior of the original model. Experiments across multiple benchmark datasets show that FEDORAachieves competitive predictive performance compared to state–of–the–art machine learning, deep learning, and neuro–fuzzy baselines, while producing concise, human–understandable explanations.}
}
```

# How to Use

All commands must be run from the root of the repository. In the examples, replace:

| Placeholder | Meaning | Example |
|---|---|---|
| `<DATASET>` | name of the dataset folder inside `dataset/` | `iris` |
| `<LABEL>` | name of the class column | `class` |
| `<K>` | number of fuzzy terms: `k3`, `k5` or `k7` | `k5` |

## Installation

Python 3.12 or later is required by the pinned dependencies.

```bash
git clone https://github.com/vinspdb/FEDORA.git
cd FEDORA
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins CUDA 12 packages, so it targets a machine with an NVIDIA GPU.

## Step 1: Prepare the Dataset

Create a folder with the training and test splits:

```
dataset/
└── <DATASET>/
    ├── fold_train.csv
    └── fold_test.csv
```

- Files are comma-separated, with a header row.
- All features must be numeric.

The repository includes `iris` as an example.

## Step 2: Fuzzification step

```bash
python -m fuzzification.fuzzify <DATASET> -b dataset -l <LABEL> -o fuzzified/<DATASET>
```

Membership functions are fitted on the training set only, then applied to both splits. By default, the 3-, 5- and 7-term versions are all generated (use `-n 5` to generate only one).

Output: `fuzzified/<DATASET>/*.parquet` and `fuzzy_params/<DATASET>_fuzzy_params.csv`.

## Step 3: Multi-Patch Image Encoding

```bash
python -m image_encoding.tab2img <DATASET> <K>
```

Each feature becomes a patch and each pixel of the patch encodes a membership degree.

Output: images and labels (`.npy`) in `image/<K>/<DATASET>/`.

## Step 4: ViT Training

```bash
python -m neural_network.fit_vit --dataset <DATASET> --terms <K>
```

Runs 20 Hyperopt trials, with up to 200 epochs each and early stopping. 20% of the training set is used for validation.

Output: `model/`, `config/`, `metrics/` and `log/`.

## Step 5: Evaluate

```bash
python -m neural_network.eval_vit --dataset <DATASET> --terms <K>
```

Prints the classification report, AUROC and AUPRC on the test set.

## Step 6: Integrated Gradients

```bash
python -m rules_extraction.compute_ig --dataset <DATASET> --terms <K>
```

Computes pixel attributions for the correctly classified training samples.

Output: `xai_test/<DATASET>/`.

## Step 7: IF-THEN the Class Prototypes

```bash
python -m rules_extraction.make_proto --dataset <DATASET> --terms <K>
```

Averages the attributions per class and keeps the relevant fuzzy terms at thresholds 0.25, 0.5 and 0.75.

Output: `xai_active_patch/<DATASET>/`.

## Step 8: Surrogate Model

```bash
python -m rules_extraction.surrogate --dataset <DATASET> --terms <K>
```

Builds a fuzzy IF–THEN rule classifier from the prototypes and prints its confusion matrix and classification report on the test set, for each threshold.

## Full Example (Iris, 5 terms)

```bash
python -m fuzzification.fuzzify iris -b dataset -l class -o fuzzified/iris
python -m image_encoding.tab2img iris k5
python -m neural_network.fit_vit --dataset iris --terms k5
python -m neural_network.eval_vit --dataset iris --terms k5
python -m rules_extraction.compute_ig --dataset iris --terms k5
python -m rules_extraction.make_proto --dataset iris --terms k5
python -m rules_extraction.surrogate --dataset iris --terms k5
```
