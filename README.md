# SELFIES GRU-VAE & Multi-Objective Latent Optimization

<!-- *(Repository name is `CMASv2`, though this codebase implements the **SELFIES GRU-VAE + Multi-Task Latent Optimization** pipeline rather than a graph transformer / diffusion architecture.)* -->

This repository trains a Bidirectional-GRU Variational Autoencoder (VAE) over **SELFIES** molecular representations, fits differentiable **AKT1 activity** and **ADMET** property oracles in the 128-dimensional VAE latent space, and performs gradient-based multi-objective latent-space walks using **PCGrad** and **Nash-MTL** variants to discover molecules passing all target property thresholds.

## Overview

1. **SELFIES GRU-VAE (`Generators/MolSelfiesVAE.py`, `Generators/SelfiesVAE.py`)**
   - Bidirectional-GRU encoder (`embed_dim=128`, `hidden_dim=256`, bidirectional → `512` → `latent_dim=128` `mu` / `logvar`).
   - Unidirectional-GRU decoder (`hidden_dim=256`) with projected latent injection (`z_proj_dim=64`) at every decoding step.
   - WordLevel HuggingFace tokenizer (`vocab/selfies_vocab.json`, 152 tokens including `<pad>`, `<unk>`, `<s>`, `</s>`).
   - Exposes a SMILES-level API (`encode_molecule`, `generate_molecule` with latent-perturbation retries if a decoded SELFIES fails RDKit sanitization).
   - Supports two-phase training (`train_selfies_vae.py`): ChEMBL pretraining and AKT1 fine-tuning, with AMP (`GradScaler`), optional DDP (`torch.distributed`), linear KL annealing (`min_kl_weight` floor + `free_bits`), optional reconstruction/KL PCGrad (`--grad_surgery pcgrad`), LR scheduling (`plateau`, `cosine`, `none`), and early stopping.

2. **Latent-Space Oracles (`Models/`)**
   - **AKT1 Activity Classifier (`Models/ActivityClassifier/`)**: `LatentPredictor` MLP (`128 → 256 → 64 → 1`) trained on AKT1 compounds (`AKT1 CHEMBL.xlsx`, binarized at `pChEMBL >= 6.0`).
   - **ADMET Oracles (`Models/AdmetClassifier/`)** — three interchangeable latent-space architectures (all wrapped with temperature-scaled sigmoid `T=2.0` at walk time):
     - **Multi-Head MLP (`train_multitask_selfies.py`, `utils/ADMETClassifier.py`, `utils/ScoringEngine.py`)**: Shared `128 → 1024 → 512` encoder (`BatchNorm1d`, `SiLU`, `Dropout(0.4)`) with per-task `512 → 256 → 1` heads.
     - **GrowNet (`grownet_oracle.py`, `train_multitask_grownet.py`, `utils/GrowNetADMETClassifier.py`)**: Per-task gradient-boosted shallow MLP ensemble (`WeakLearner` with feature stacking `[z || h_{k-1}]`), exposed via `GrowNetScoringEngine`.
     - **Self-Attention (`attention_oracle.py`, `train_attention_admet.py`, `utils/AttentionADMETClassifier.py`)**: Per-task Pre-LN Transformer over patched latent tokens (`[CLS]` + `P` patches + sinusoidal positional encoding), exposed via `AttentionScoringEngine`.

3. **Multi-Objective Latent-Space Walks (`src/`)**
   Starting from the `GOLDEN_SCAFFOLD` (`O=C(Cc1nc(N2CCOCC2)cc(=O)[nH]1)N1CCc2ccccc21`), each walker computes per-task gradients $\nabla_z \mathcal{L}_t(z)$, resolves gradient conflicts, applies L2 prior regularization ($\lambda_{\text{prior}} z$), clamps $z \in [-3, 3]$, decodes to SMILES, and writes passing molecules to CSV:
   - `src/pcgrad_only_selfies.py` — Baseline PCGrad walk (Yu et al., 2020).
   - `src/pcgrad_dynamic_selfies.py` — Gap-weighted + deadlock-boosting PCGrad (`--boost_factor`, `--deadlock_ratio`).
   - `src/pcgrad_epsilon_greedy_selfies.py` — $\varepsilon$-greedy PCGrad (`--epsilon`, `--noise_scale`).
   - `src/nash_mtl_walk_selfies.py` — Baseline Nash-MTL bargaining game walk (Navon et al., 2022, solved via `cvxpy`).
   - `src/nash_mtl_dynamic_selfies.py` — Gap-weighted + deadlock-boosting Nash-MTL.
   - `src/nash_epsilon_greedy_selfies.py` — $\varepsilon$-greedy Nash-MTL.

## Repository Structure

```text
.
├── configs/
│   └── paths_selfies.yaml              # Model, vocab, and dataset paths for walkers
├── data/
│   ├── preprocess_selfies.py           # CLI shim delegating to smiles_to_selfies.py
│   └── smiles_to_selfies.py            # SMILES -> SELFIES conversion, vocab builder, .npy export
├── Datasets/
│   └── SELFIESDataset.py               # BinarySELFIESDataset (.npy mmap) & SELFIESTextDataset
├── Generators/
│   ├── MolSelfiesVAE.py                # Bi-GRU encoder / GRU decoder VAE architecture
│   ├── SelfiesVAE.py                   # High-level VAE wrapper, SMILES<->SELFIES, training loop
│   └── metrics.py                      # Validity, uniqueness, novelty, token reconstruction accuracy
├── Models/
│   ├── ActivityClassifier/
│   │   ├── AKT1 CHEMBL.xlsx            # AKT1 bioactivity dataset
│   │   ├── latent_dataset_selfies.pt   # Pre-encoded AKT1 latent vectors + binary labels
│   │   ├── checkpoints/
│   │   │   └── activity_classifier_mlp_selfies.pt
│   │   ├── create_activity_latent_selfies.py
│   │   ├── train_mlp_selfies.py
│   │   └── evaluate_mlp_selfies.py
│   └── AdmetClassifier/
│       ├── create_multitask_dataset_selfies.py
│       ├── train_multitask_selfies.py
│       ├── evaluate_multitask_selfies.py
│       ├── grownet_oracle.py
│       ├── train_multitask_grownet.py
│       ├── evaluate_grownet_selfies.py
│       ├── attention_oracle.py
│       ├── train_attention_admet.py
│       └── evaluate_attention_selfies.py
├── src/
│   ├── pcgrad_only_selfies.py
│   ├── pcgrad_dynamic_selfies.py
│   ├── pcgrad_epsilon_greedy_selfies.py
│   ├── nash_mtl_walk_selfies.py
│   ├── nash_mtl_dynamic_selfies.py
│   └── nash_epsilon_greedy_selfies.py
├── utils/
│   ├── ActivityClassifier.py
│   ├── ADMETClassifier.py
│   ├── GrowNetADMETClassifier.py
│   ├── AttentionADMETClassifier.py
│   ├── ScoringEngine.py
│   └── utils.py                        # YAML config loader
├── vocab/
│   └── selfies_vocab.json              # Pre-built 152-token SELFIES WordLevel tokenizer
├── train_selfies_vae.py                # CLI entry point for VAE pretraining / fine-tuning
├── eval_finetuned.py                   # Evaluate validity, uniqueness, and AKT1 Tanimoto similarity
└── LICENSE
```

## Dependencies

Core Python packages used across the codebase:

- `torch`
- `numpy`, `pandas`, `openpyxl` (for reading `AKT1 CHEMBL.xlsx`)
- `rdkit`
- `selfies`
- `transformers`, `tokenizers`
- `scikit-learn`
- `cvxpy` (for Nash-MTL walkers)
- `pyyaml`, `tqdm`

## Usage

### 1. Preprocess SMILES Corpora to Tokenized SELFIES

Preprocess a ChEMBL SMILES corpus (building the tokenizer) and an AKT1 SMILES corpus (reusing the same vocabulary):

```bash
python data/smiles_to_selfies.py \
    --input ./data/ChemBL_Smiles.txt \
    --out_npy ./data/ChemBL_Selfies.npy \
    --vocab_out ./vocab/selfies_vocab.json \
    --build_vocab

python data/smiles_to_selfies.py \
    --input ./data/AKT1_smiles.txt \
    --out_npy ./data/AKT1_Selfies.npy \
    --vocab_out ./vocab/selfies_vocab.json
```

*(Note: raw ChEMBL/AKT1 `.txt` corpora, `.npy` arrays, and trained VAE/ADMET checkpoints are not included in git; `vocab/selfies_vocab.json`, `Models/ActivityClassifier/AKT1 CHEMBL.xlsx`, `latent_dataset_selfies.pt`, and `activity_classifier_mlp_selfies.pt` are provided.)*

### 2. Pretrain and Fine-Tune the SELFIES GRU-VAE

```bash
# Phase 1: Pretrain on ChEMBL
python train_selfies_vae.py --mode pretrain \
    --dataset ./data/ChemBL_Selfies.npy \
    --vocab ./vocab/selfies_vocab.json \
    --save_dir ./ckpts/chembl_v3 \
    --epochs 300 --batch_size 2048 --lr 1e-3 \
    --kl_ramp 30 --max_beta 0.10 --free_bits 0.5 \
    --patience 30 --min_delta 0.001

# Phase 2: Fine-tune on AKT1
python train_selfies_vae.py --mode finetune \
    --dataset ./data/AKT1_Selfies.npy \
    --vocab ./vocab/selfies_vocab.json \
    --weights ./ckpts/chembl_v3/selfies_vae_weights.pt \
    --save_dir ./ckpts/akt1_v3 \
    --epochs 150 --batch_size 256 --lr 1e-4 \
    --kl_ramp 15 --max_beta 0.10 --free_bits 0.5 \
    --patience 25 --min_delta 0.001
```

Evaluate generation quality and Tanimoto similarity against a reference SMILES file:

```bash
python eval_finetuned.py \
    --weights ./ckpts/akt1_v3/selfies_vae_weights.pt \
    --vocab ./vocab/selfies_vocab.json \
    --ref ./data/AKT1_smiles.txt \
    --n 500 --temp 0.7 --sample_mode all --noise 0.5
```

### 3. Build Latent Datasets and Train Property Oracles

**Activity Classifier (AKT1):**

```bash
python Models/ActivityClassifier/create_activity_latent_selfies.py \
    --vae ./ckpts/akt1_v3/selfies_vae_weights.pt \
    --vocab ./vocab/selfies_vocab.json

python Models/ActivityClassifier/train_mlp_selfies.py
python Models/ActivityClassifier/evaluate_mlp_selfies.py
```

**ADMET Classifiers** (requires per-task `*_train_set.csv` / `*_test_set.csv` folders under `Models/AdmetClassifier/Auto_ML_dataset/`):

```bash
# Encode train/test ADMET latent datasets (--variant pretrain or akt1)
python Models/AdmetClassifier/create_multitask_dataset_selfies.py \
    --variant pretrain \
    --vae ./ckpts/chembl_v3/selfies_vae_weights.pt \
    --vocab ./vocab/selfies_vocab.json

# Option A: MultiHeadADMET MLP
python Models/AdmetClassifier/train_multitask_selfies.py --variant pretrain
python Models/AdmetClassifier/evaluate_multitask_selfies.py --variant pretrain

# Option B: Per-task GrowNet ensembles -> ckpts/grownet_admet/{variant}/{task}.pt
python Models/AdmetClassifier/train_multitask_grownet.py --variant pretrain
python Models/AdmetClassifier/evaluate_grownet_selfies.py --variant pretrain

# Option C: Per-task AttentionOracles -> ckpts/attention_admet/{variant}/{task}.pt
python Models/AdmetClassifier/train_attention_admet.py --variant pretrain
python Models/AdmetClassifier/evaluate_attention_selfies.py --variant pretrain
```

### 4. Run Latent-Space Optimization Walks

Configure checkpoint paths in [configs/paths_selfies.yaml](configs/paths_selfies.yaml) (or point `SELFIES_PATHS_YAML` to a custom YAML file), then run any walker:

```bash
# Baseline walkers (use ScoringEngine by default, except pcgrad_only_selfies.py
# which currently swaps to AttentionScoringEngine at its __main__ block)
python src/pcgrad_only_selfies.py
python src/nash_mtl_walk_selfies.py

# Dynamic task-priority walkers
python src/pcgrad_dynamic_selfies.py --boost_factor 8.0 --deadlock_ratio 0.75
python src/nash_mtl_dynamic_selfies.py --boost_factor 8.0 --deadlock_ratio 0.75

# Epsilon-greedy exploration walkers
python src/pcgrad_epsilon_greedy_selfies.py --epsilon 0.10 --noise_scale 0.05
python src/nash_epsilon_greedy_selfies.py --epsilon 0.10 --noise_scale 0.05
```

To use `GrowNetScoringEngine` or `AttentionScoringEngine` in any walker script, swap the `ScoringEngine(...)` instantiation in its `__main__` block for `GrowNetScoringEngine` (`utils/GrowNetADMETClassifier.py`) or `AttentionScoringEngine` (`utils/AttentionADMETClassifier.py`).

### Target Property Thresholds

Walkers evaluate molecules against up to 12 objectives (skipping any task not returned by the active scoring engine):

| Property | Direction | Threshold |
|----------|-----------|-----------|
| `potency` | high ($\ge$) | `0.5` |
| `Caco2_permeability` | high ($\ge$) | `0.6` |
| `HLM_stability` | high ($\ge$) | `0.6` |
| `RLM_stability` | high ($\ge$) | `0.6` |
| `hERG_inhibition` | low ($\le$) | `0.3` |
| `BBBP` | low ($\le$) | `0.3` |
| `CYP3A4_inhibition` | low ($\le$) | `0.4` |
| `P-gp_substrate` | low ($\le$) | `0.4` |
| `CYP1A2_inhibition` | low ($\le$) | `0.4` |
| `CYP2C9_inhibition` | low ($\le$) | `0.4` |
| `CYP2C19_inhibition` | low ($\le$) | `0.4` |
| `CYP2D6_inhibition` | low ($\le$) | `0.4` |
