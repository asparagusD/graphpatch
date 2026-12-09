# GraphPatch: data-efficient cross-resolution S11 prediction of single-band pixelated antennas using GATv2

This repository holds the code, notebooks and web app behind the letter *"Data-Efficient Cross-Resolution S11 Prediction of Single-Band Pixelated Antennas Using GATv2"* (M. N. Rahman, Md. N. U. Tanim, S. M. R. H. Shawon, A. Billah and S. K. Aditya). The manuscript is **under review** and has not been published.

A graph attention network (GATv2) predicts the full |S11| spectrum of a pixelated patch antenna (201 points, 1–4 GHz) from its binary metal pattern:

- **One architecture for every resolution.** Each pattern is a graph, and a metal-only pooled readout gives a fixed 256-dimensional representation. A single network of **587,129 parameters** therefore handles 12×12, 15×15, 25×25, 35×35 and 45×45 without changes.
- **Cross-resolution learning.** The model is pretrained on about 100k 25×25 antennas. It is then adapted to each of 12×12, 15×15, 35×35 and 45×45 using only **4,000 training antennas** per resolution.
- **Replay-based fine-tuning.** Every minibatch is half target-resolution data and half replayed 25×25 data, which limits catastrophic forgetting.
- **Results.** Over the four target resolutions the surrogate averages **MAE 0.3958 dB** and **RMSE 1.1764 dB**. That is 26.68% and 18.52% below a CNN baseline that needs 42.8–524.3 M parameters per resolution.
- **GraphPatch web app.** Draw a pattern and see the predicted S11 update in real time, with no full-wave simulation.

---

## Contents

- [Web app](#web-app)
- [Headline results (Table I)](#headline-results-table-i)
- [Method](#method)
- [Datasets](#datasets)
- [Training protocol](#training-protocol)
- [Earlier results (natural distribution)](#earlier-results-natural-distribution)
- [Model lineage](#model-lineage)
- [Baseline: the Gupta et al. CNN](#baseline-the-gupta-et-al-cnn)
- [Research log: every notebook](#research-log-every-notebook)
- [Source modules](#source-modules)
- [Conventions and safeguards](#conventions-and-safeguards)
- [Running the notebooks](#running-the-notebooks)
- [Drive layout and key artifacts](#drive-layout-and-key-artifacts)
- [Scope and caveats](#scope-and-caveats)
- [Citation](#citation)

---

## Web app

**GraphPatch: https://asparagusd.github.io/graphpatch/**

A static web app that runs the surrogate in your browser. Choose a 12×12, 15×15, 25×25, 35×35 or 45×45 grid and draw the metal pattern. The predicted |S11| curve, the −10 dB reference, the functioning verdict and the bands update on every edit. Nothing is sent to a server: the model runs with onnxruntime-web (WebAssembly) in a Web Worker. Patterns can be shared as links and exported as CSV.

- **Model:** one set of weights covers all five grids: `ch52_bal_ft45_s0` (Chunk 52, seed 0). It was trained on the same balanced datasets as the letter's models, using a sequential replay chain (12 → 15 → 35 → 45). The letter's per-resolution models are separate weight sets (Chunk 54). On every target grid the two are statistically indistinguishable in paired tests (see [Table I](#headline-results-table-i)).
- **Accuracy (Chunk 52 test sets):** MAE 0.495 / 0.454 / 0.393 / 0.314 / 0.310 dB on 12 / 15 / 25 / 35 / 45. Multi-band designs are outside what the model learned, and the app flags them.
- **Parity:** the browser reproduces the Python reference (frozen graph builder + PyTorch, float64) to within 2.2e-5 dB on 48 golden fixtures. The contract is 1e-4 dB.
- **Speed (Ryzen 5 5600X desktop):** about 14 ms per prediction at 12×12 and 225 ms at 45×45. The first visit downloads about 6 MB.
- **Code and docs:**
  - [`webapp/`](webapp): the app (Vite, React, TypeScript)
  - [`webapp/README.md`](webapp/README.md): how to run it, re-export the model, the parity contract, limitations
  - [`export/`](export): the Python reference and ONNX export
  - [`docs/verification.md`](docs/verification.md): final checks and performance
  - [`docs/deployment.md`](docs/deployment.md): GitHub Pages deployment

---

## Headline results (Table I)

The GATv2 is fine-tuned independently for each target resolution from the same pretrained 25×25 checkpoint θ₀ (Chunk 54, `ind_ft{N}_s0`). The CNN of Gupta *et al.* is trained separately at each resolution (Chunk 53, `cnn{N}_bal_s0`). Both use the same balanced test sets: 500 antennas per resolution, single-band and non-functioning only. All values are seed 0; **bold marks the lower error**.

| Model | MAE 12×12 | MAE 15×15 | MAE 35×35 | MAE 45×45 | **Avg MAE** | RMSE 12×12 | RMSE 15×15 | RMSE 35×35 | RMSE 45×45 | **Avg RMSE** | Parameters (per resolution) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GATv2** | **0.497** | **0.453** | **0.319** | **0.314** | **0.3958** | **1.390** | **1.286** | **0.992** | **1.037** | **1.1764** | 587,129 (all) |
| CNN (Gupta *et al.*) | 0.584 | 0.631 | 0.469 | 0.475 | 0.5398 | 1.512 | 1.669 | 1.300 | 1.295 | 1.4438 | 42.8 M / 63.5 M / 319.5 M / 524.3 M |

All errors are in dB. Averaged over the four resolutions, the GATv2 reduces MAE by **26.68%** and RMSE by **18.52%**.

**Chunk 54's paired comparisons on the same test antennas:**

- **vs the CNN:** the GATv2 is better in both MSE and MAE at every resolution. Every 95% interval excludes zero.
- **vs zero-shot θ₀:** fine-tuning cuts the error sharply at every resolution:

  | Grid | Zero-shot MAE (dB) | Fine-tuned MAE (dB) | Zero-shot MSE (dB²) | Fine-tuned MSE (dB²) |
  |---|---:|---:|---:|---:|
  | 12×12 | 0.850 | 0.497 | 5.059 | 1.933 |
  | 15×15 | 0.785 | 0.453 | 4.351 | 1.653 |
  | 35×35 | 0.524 | 0.319 | 2.138 | 0.985 |
  | 45×45 | 0.619 | 0.314 | 2.931 | 1.076 |

- **Retention on 25×25:** θ₀ scores MSE 1.3175 dB² and MAE 0.3742 dB on the 25×25 test set. After fine-tuning, the 25×25 MSE rises by only +0.074, +0.049, +0.119 and +0.039 dB² for the 12, 15, 35 and 45 runs.
- **vs the sequential chain (Chunk 52, the web app's model):** no significant difference on any target grid.

---

## Method

### Graph representation

A pattern is a binary matrix C ∈ {0,1}^(N×N): 1 for metal, 0 for air. Adjacent pixels overlap by 1% (each pixel is drawn at 1.011× its pitch), so pixels that touch only at a corner still conduct. A fixed block of seed pixels around the coaxial feed is always metal. The frozen graph builder (`build_pyg_graph`, Chunk 5 / Chunk 12) turns C into a graph:

- **Nodes:** all N² pixels, metal or air, plus one **virtual node** at index N².
- **Node features (6):**
  - χ: metal (0/1)
  - ξ = c/(N−1) and η = r/(N−1): the normalised column and row, zero-based
  - β: seed flag (−1 on the virtual node)
  - ρ = √((r−r_s)² + (c−c_s)²) / N: distance to the seed centroid
  - κ: whether the pixel belongs to the feed's **8-connected** metal component. This sixth feature is added at load time by `AppendFeedComponentFeature` (`src/feed_component.py`).
- **Edges:**
  - bidirectional 4-connected local edges, with attributes `[type, direction]`, where type encodes the metal/air state of both ends
  - bidirectional global edges between the virtual node and **every metal pixel** (type 4), so distant conducting regions can exchange information

### Encoder

`src/model.py`, `AntennaGNN`:

```
input_proj (Linear 6 → 128)         edge_proj (Linear 2 → 16)
        │
4 blocks × 2 GATv2 layers   (8 heads × 16 = 128, edge_dim 16; LayerNorm, residual, ReLU;
        │                    conv dropout 0.1 from block 2 on)
        ├── mean pool over METAL pixel nodes ──┐
        └── virtual-node state ────────────────┴─ concat (256) → Linear 256→256
                                                         → Linear 256→512, ReLU, dropout 0.1, LayerNorm
                                                         → Linear 512→201  → z-scored |S11|, 201 points
```

GATv2 applies its nonlinearity before the attention vector, so how a node ranks its neighbours depends on the receiving node (Brody *et al.*, ICLR 2022). Attention is normalised over each node's neighbourhood, including the node itself. Each layer updates a node as `q ← ReLU(LN(u) + q)`. Because pooling covers metal pixels only and the virtual node connects only to metal, the same weights apply to any grid size.

### Normalisation

Targets are standardised at each frequency: `z_k = (s_k − mean_k) / (std_k + 1e-8)`. Predictions are converted back with `dB = z * s11_std + s11_mean`. The statistics are the canonical `s11_mean.npy` / `s11_std.npy` (201 values each). They are fixed and never recomputed for a target resolution.

### Cross-resolution learning

1. **Pretrain** on 25×25 to get θ₀ (`best_model.pt`, Chunk 7).
2. **Zero-shot:** apply θ₀ directly to an unseen resolution, with no target training.
3. **Fine-tune independently per target resolution,** each run starting from θ₀ with all parameters trainable (Chunk 54). Each minibatch pairs target-resolution samples with replayed 25×25 samples, to mitigate catastrophic forgetting.

`best_model.pt` has 5 inputs. Before fine-tuning it is widened to 6 by adding a **zero** column for κ. This leaves its outputs unchanged, which the notebooks check in float64 to within 1e-5 dB.

---

## Datasets

The MATLAB generator `alternate.m` (V3.1.1) produces each antenna. The physical geometry is identical across datasets: an air substrate and a patch about 32.4 mm wide. Only the pixel resolution and the pattern change. |S11| is computed at 201 points over 1–4 GHz (15 MHz step) with the method-of-moments solver of the MATLAB Antenna Toolbox.

**Labels:**
- **Resonant (functioning), `LABEL_MIN`:** the true curve's minimum is below −10 dB.
- **Band:** a dip below −10 dB with at least 3 dB prominence, at least 150 MHz (10 points) from the next dip. This is exactly `scipy.signal.find_peaks(-y, height=10, prominence=3, distance=10)`.

### Source resolution: 25×25

99,833 antennas, split 80/10/10 (79,866 / 9,984 / 9,983). The split was stratified with seed 42 (`indices.json`, Chunk 5). This is the natural generator distribution: 56.9% resonant, mostly single-band, with resonances concentrated at 3.5–4 GHz.

### Target resolutions: 12×12, 15×15, 35×35, 45×45 (Chunk 51)

The letter's target datasets are **balanced**, with about 50% single-band and 50% non-resonant antennas. Chunk 51 builds them from every simulated antenna of each grid:

1. **Classify** each antenna from its true curve.
2. **Filter:** keep single-band and non-functioning antennas; drop dual-band, 3+-band and functioning antennas with no resolvable band.
3. **De-duplicate** identical patterns within a grid, so no pattern can sit in two splits.
4. **Sample exactly 5,000** per grid, 2,500 per class where available.
5. **Split 4,000 / 500 / 500** (80/10/10), stratified by class.

| Grid | Pixel pitch | Simulated | Selected | Train / val / test | Single-band share |
|---|---|---:|---:|---|---:|
| 12×12 | ≈ 2.70 mm | 7,000 | 5,000 | 4,000 / 500 / 500 | 50.0% |
| 15×15 | ≈ 2.16 mm | 6,367 | 5,000 | 4,000 / 500 / 500 | 50.0% |
| 35×35 | 0.925 mm | 4,988 + 1,997 extra | 5,000 | 4,000 / 500 / 500 | 50.7% |
| 45×45 | 0.720 mm | 6,984 | 5,000 | 4,000 / 500 / 500 | 52.0% |

About 80% of the new val/test antennas were in the training pools of earlier 12/15/35/45 models. Every model in the letter therefore restarts from `best_model.pt`, which saw only 25×25.

A 55×55 set was simulated as well, but it is **excluded** from every result since Chunk 28.

---

## Training protocol

- **Pretraining (Chunk 7):**
  - loss: MSE on z-scored targets
  - optimiser: Adam, lr 1e-3, batch 128
  - early stopping with patience 20
  - hardware: Google Colab, NVIDIA A100
- **Fine-tuning (Chunk 54), one independent run per target resolution:**
  - each minibatch of 64 is exactly 32 target + 32 replayed 25×25 antennas
  - each epoch uses all 4,000 target training antennas plus a fresh random draw of 4,000 from the 79,866 25×25 training antennas
  - with equal halves, the batch MSE equals the letter's objective `J_adapt = ½ [J(D_t) + J(D_r)]`
  - optimiser: Adam, lr 1e-4, weight decay 1e-4, gradient clipping 1.0
  - schedule: ReduceLROnPlateau (factor 0.5, patience 5) on target val MSE; early stopping with patience 10; at most 60 epochs
  - the checkpoint with the lowest target val MSE is kept
  - normalisation statistics fixed
- **CNN baseline (Chunk 53):**
  - one model per resolution, trained on the same 4,000-antenna training sets
  - optimiser: NAdam, lr 1e-3, batch 256
  - loss: raw-dB MSE

---

## Earlier results (natural distribution)

Before the balanced study, the GATv2 and the CNN were compared on each grid's **natural** distribution (Chunks 42–50). Those test sets include multi-band antennas, so the numbers below are **not comparable with Table I**. The GATv2 here is the sequential five-grid model `ch44_ft15_from4_replay_p100_s0`.

| Grid | Test antennas | MAE (dB): GATv2 | MAE (dB): Gupta CNN | MSE (dB²): GATv2 | MSE (dB²): Gupta CNN |
|---|---:|---:|---:|---:|---:|
| 12×12 | 700 | **0.489** | 0.560 | **1.812** | 2.300 |
| 15×15 | 637 | **0.506** | 0.674 | **2.106** | 3.109 |
| 25×25 | 9,983 | 0.389 | **0.380** | 1.391 | **1.293** |
| 35×35 | 499 | **0.327** | 0.479 | **1.128** | 1.984 |
| 45×45 | 699 | **0.309** | 0.415 | **1.125** | 1.747 |

At 25×25, the CNN has 166 M parameters and about 80k training antennas, and it is slightly better there. The 25×25-only GATv2 reaches MAE 0.374 and MSE 1.318. The 25×25 CNN figures are recorded values from Chunk 36's report, because its checkpoint no longer exists.

**Other findings:**
- **Data efficiency, 25×25 (Chunk 37):** the GATv2 reaches its full-data AUROC (within 0.01) with ≤ 5,000 training antennas; the CNN needs about 10,000.
- **Grid difficulty (Chunk 40):** 45×45 is not significantly easier than 35×35.
- **Error budget (Chunk 28):** MSE is dominated by broadband error, not by deep dips.
- **Extra 35×35 data (Chunks 45, 50):** 1,997 extra antennas give only a small gain, mostly from longer training.

---

## Model lineage

```
best_model.pt  (θ₀)                   Chunk 7   25×25 only; 5 inputs, 587,001 parameters
   │  + zero 6th input column (exact)
   │
   ├──▶ ch54_ind_ft{12,15,35,45}_s0.pt        Chunk 54  independent replay fine-tunes (50% target / 50% 25×25)
   │                                                     ★ THE LETTER'S MODELS (Table I)
   │
   ├──▶ ch52_bal_ft12 → bal_ft15 → bal_ft35 → bal_ft45_s0.pt
   │                                          Chunk 52  sequential chain on the balanced data,
   │                                                     replaying all five grids   ★ WEB APP MODEL
   │
   └──▶ backbone_no55.pt                      Chunk 30  natural data, 35+45 with 25×25 replay
           ├──▶ ch42_ft12_replay_p100_s0 ──▶ ch44_ft15_from4_replay_p100_s0   (natural-distribution five-grid model)
           └──▶ ch45_replay35_new100_s0 ──▶ ch50_* chain                       (not adopted)
```

The asymmetric-loss, classification-head and resonator-cascade experiments (Chunks 22–31) are not in any adopted lineage.

---

## Baseline: the Gupta et al. CNN

A reproduction of the forward CNN in Gupta *et al.*, "Tandem neural network based design of multiband antennas," IEEE TAP 2023, Fig. 4:

- **Convolutional part:** three blocks (64/128/256 channels, BatchNorm, LeakyReLU 0.2).
- **Fully connected part:** 1000 → 500 → 201, with dropout 0.4.

The CNN flattens its feature maps before the fully connected layers, with no adaptive pooling. Its first fully connected layer therefore has **256 · N² · 1000** weights, and the model grows with the grid:

| Grid | Total parameters | Share in the first FC layer |
|---|---:|---:|
| 12×12 | 42,771,473 | 86% |
| 15×15 | 63,507,473 | 91% |
| 25×25 | 165,907,473 | 96% |
| 35×35 | 319,507,473 | 98% |
| 45×45 | 524,307,473 | 99% |

---

## Research log: every notebook

Notebooks are numbered in the order they were run. Gaps in the numbering (16, 18, 19, 24, 32–34, 38, 39) are chunks that were planned and dropped.

### Phase 1: data, graphs and the 25×25 base model

| Notebook | What it does | Outcome |
|---|---|---|
| `chunk01_data_exploration` | Loads the raw `.mat` files; explores patterns, S11 curves and resonances. | Dataset understood; seed masks derived. |
| `chunk02_graph_construction` | Designs the pixel graph: features, 4-connected edges, virtual node. | Graph spec fixed. |
| `chunk03_cnn_baseline` | Adaptive-pooling CNN baseline on 25×25 (Kaggle). | `cnn_best.pt`. |
| `chunk04-pyg-foundations` | PyTorch Geometric setup. | Environment verified. |
| `chunk05_build_dataset` | Builds all PyG graphs and the stratified splits (seed 42). | Processed zips, `indices.json`. |
| `chunk06_model_architecture` | Shape and parameter checks of `AntennaGNN`. | 587,001 parameters verified. |
| `chunk07_training` | Pretrains the GATv2 on 25×25. | `best_model.pt` (θ₀). |
| `chunk08_evaluation` | GNN vs CNN on 25×25 test. | GNN MAE 0.374 vs CNN 0.391. |

### Phase 2: interpretability

| Notebook | What it does | Outcome |
|---|---|---|
| `chunk09_attention_visualization` | GATv2 attention maps on 25×25. | Attention figures. |
| `chunk10_path_analysis` | Path-length features and counterfactual pixel flips. | Path and ablation results. |
| `chunk11_latent_analysis` | UMAP of the 256-d readout. | Latent-space figures. |
| `chunk17_path_viz` | Attention-maximising path from the feed to the patch edge. | Path figures. |

### Phase 3: transfer to 35/45 (and 55)

| Notebook | What it does | Outcome |
|---|---|---|
| `cleanup_v1_artifacts` | Quarantines v1.0 artifacts made under a normalisation defect. | Clean v2.0 workspace. |
| `chunk12_finetune_data_prep` | Graphs and splits for 35/45/55; defines the normalisation contract. | `finetune_*_indices.json`. |
| `chunk13_transfer_strategy` | Freezing depth and learning rates. | Full fine-tune, lr 1e-4. |
| `chunk14_active_learning`, `chunk14a_random_arm_and_power` | Simulated active learning and a power analysis. | Effect below seed noise; deferred. |
| `chunk15_finetuned_evaluation` | Zero-shot vs fine-tuned on 35/45/55. | Fine-tuning recovers most of the gap. |
| `chunk20_dataset_structure` | Percolation vs self-averaging across grids. | Inconclusive. |
| `chunk_prereq_multigrid_cache` | Local caching of multi-grid graphs. | Faster loading. |

### Phase 4: the depth-bias investigation

| Notebook | What it does | Outcome |
|---|---|---|
| `chunk21_depth_diagnostics` | Under-prediction of deep resonances. | Depth bias confirmed. |
| `chunk22_loss_surgery`, `chunk_seed_stability` | Loss variants; five-seed stability. | Weighted MSE wins on AUROC; depth criterion still fails. |
| `chunk23_classification_head` | Functioning-classification head. | Rejected. |
| `chunk25_asymmetric_loss_sweep`, `chunk26_frontier_scaleup`, `chunk27_stratified_reaudit`, `chunk27b_fnr_reconciliation` | Asymmetric-loss sweeps and audits. | κ = 1.5 selected; not adopted later. |
| `chunk28_unified_measurement` | Every model on every set in one pass. | MSE is broadband-dominated; 55×55 excluded. |

### Phase 5: the resonator-cascade head (a negative result)

| Notebook | What it does | Outcome |
|---|---|---|
| `chunk29_cascade_diagnostics_v2` | Resonator representability; labels; spectral features. | `LABEL_MIN` canonical; 8-connected conductor confirmed. |
| `chunk30_backbone_targets_cache`, `chunk30b_backbone_targets_cache` | `backbone_no55` and embedding caches. | `backbone_no55.pt`. |
| `chunk31_head_design` | Cascade head on frozen embeddings. | Gate failed; stopped. |

### Phase 6: new grids and the natural-distribution CNN comparison

| Notebook | What it does | Outcome |
|---|---|---|
| `chunk35_classification_metrics` | AUROC, balanced accuracy, macro-F1 at −10 dB. | Classification table. |
| `chunk36_gupta_cnn_25x25` | Gupta CNN at 25×25. | MSE 1.293, MAE 0.380. |
| `chunk37_data_efficiency` | Nested 5k–40k subsets, GNN vs CNN. | GNN saturates AUROC with fewer antennas. |
| `chunk40_test_mse_per_grid` | `backbone_no55` on 25/35/45. | 45×45 not significantly easier. |
| `chunk41_preprocess_12x12`, `chunk43_preprocess_15x15` | 12×12 and 15×15 graphs with the frozen builder. | New datasets. |
| `chunk42_train_test_12x12`, `chunk44_train_test_15x15` | Fine-tune, replay, scratch and CNN arms. | Natural-distribution five-grid model. |
| `chunk45_replay_finetune_35x35_extra` | 1,997 extra 35×35 antennas. | Small gain. |
| `chunk46_s11_prediction_figures`, `chunk47_band_distribution`, `chunk48_deep_single_band_figures` | S11 figures and band counts. | Figures and tables. |
| `chunk49_gupta_cnn_35x35_45x45` | Gupta CNN at 35/45. | Natural-distribution table complete. |
| `chunk50_replay_chain_from_ch45` | 12 → 15 chain from the Chunk 45 model. | No improvement. |

### Phase 7: the balanced single-band study (the letter)

| Notebook | What it does | Outcome |
|---|---|---|
| `chunk51_balanced_single_band_data` | Builds the balanced 5,000-antenna datasets for 12/15/35/45 (4,000 / 500 / 500). | `splits/ch51_*`; leakage audit forces a restart from θ₀. |
| `chunk52_balanced_replay_finetune_gatv2` | Sequential replay chain 12 → 15 → 35 → 45 from θ₀. | `ch52_bal_ft45_s0`: **the web app model**. |
| `chunk53_balanced_gupta_cnn` | Gupta CNN per grid on the same splits. | `ch53_cnn{N}_bal_s0`: Table I's CNN row. |
| `chunk54_independent_replay_finetune` | Independent replay fine-tune per resolution (32 target + 32 25×25 per batch), as described in the letter. | `ch54_ind_ft{N}_s0`: **Table I's GATv2 row**. |

---

## Source modules

| File | Contents |
|---|---|
| `src/model.py` | `AntennaGNN` and `GATv2Block` |
| `src/feed_component.py` | `PIXEL_SIZE_MM`, `feed_rc` (the generator's feed pixel, with MATLAB rounding), the 8-connected `feed_component_mask`, and the transform `AppendFeedComponentFeature` (5 → 6 features) |
| `src/spectral.py` | Laplacian-eigenvalue features of the feed component (Chunks 29–31) |
| `src/synth.py` | Resonator synthesiser and curve fitter (Chunks 29–31) |
| `src/cascade.py` | `CascadeHead`, Hungarian matching and cascade loss (Chunk 31) |

---

## Conventions and safeguards

- **Normalisation contract:**
  - targets are stored in raw dB and z-scored at load time with the canonical statistics
  - predictions are de-normalised with the same statistics
  - the statistics are never recomputed
- **Pre-registration:** questions, selection rules and verdict wording are fixed before any result is computed.
- **One test touch:** test sets are scored in a single guarded cell. Model selection uses validation data only.
- **Reproduction harnesses:** for example, θ₀ must reproduce its recorded 25×25 test MSE 1.3175 and MAE 0.3742 to within 0.005.
- **Guards:** each notebook ends with checks that:
  - checkpoints match their SHA-256
  - inputs are unchanged and no earlier file was modified
  - every output carries the chunk's `chNN_*` prefix
- **Statistics:** 95% bootstrap intervals (1,000 resamples). Comparisons are paired on the same test antennas.
- **Reproducibility:** deterministic cuDNN, no TF32, fixed seeds.

---

## Running the notebooks

The notebooks are written for **Google Colab** with Google Drive mounted.

1. Put the data on Drive under `MyDrive/antenna_gnn/` (see the layout below).
2. Open a notebook in Colab with a GPU runtime. Each notebook clones this repository, adds `src/` to the path and mounts Drive itself.
3. Run all cells. Training queues resume across sessions.

**Main dependencies:** `torch`, `torch_geometric`, `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`, `matplotlib`, `tqdm`. Each notebook installs what it needs in its first cell.

**Using a trained model:**

```python
import sys, torch
sys.path.insert(0, 'antenna_gnn/src')
from model import AntennaGNN
from feed_component import AppendFeedComponentFeature

m = AntennaGNN(node_feat_dim=6, edge_feat_dim=2, hidden_dim=128, heads=8,
               edge_dim=16, num_blocks=4, output_dim=201)
# The letter's per-resolution model (here 35×35), or ch52_bal_ft45_s0.pt for one model covering all grids
ck = torch.load('checkpoints/ch54_ind_ft35_s0.pt', map_location='cpu', weights_only=False)
m.load_state_dict(ck['model_state']); m.eval()

g = AppendFeedComponentFeature()(graph)              # graph: 5-feature PyG Data from the frozen builder
s11_db = m(batch_of(g)) * s11_std + s11_mean          # de-normalise with the canonical statistics
```

---

## Drive layout and key artifacts

```
MyDrive/antenna_gnn/
├── data/processed/processed_{12,15,25,35,45,55}x{N}.zip   PyG graphs (raw-dB targets)
├── data/processed/processed_35x35_extra.zip               Chunk 45's 1,997 extra antennas
├── splits/   indices.json · ch51_{N}x{N}_{train,val,test}.json · older finetune*_indices.json
├── artifacts/   s11_mean.npy · s11_std.npy · seed_mask_{N}.npy · chNN_* (runs, metrics, reports)
├── checkpoints/   *.pt
└── figures/   chNN/ …
```

| Checkpoint | Role |
|---|---|
| `best_model.pt` | θ₀: the 25×25 pretrained model; zero-shot reference |
| **`ch54_ind_ft{12,15,35,45}_s0.pt`** | **the letter's GATv2 models (Table I)** |
| **`ch52_bal_ft45_s0.pt`** | **the web app's five-grid model** |
| `ch53_cnn{12,15,35,45}_bal_s0.pt` | Table I's CNN baselines |
| `ch44_ft15_from4_replay_p100_s0.pt` | natural-distribution five-grid model |
| `backbone_no55.pt`, `ch42_*`, `ch45_*`, `ch50_*` | earlier natural-distribution models |

---

## Scope and caveats

- **Single-band scope:** on 12/15/35/45, the letter's models and the web app's model saw only single-band and non-functioning antennas. Predictions for multi-band designs are outside what they learned.
- **Training distribution:** hand-drawn patterns may be unlike the generator's random patterns, so they are out of distribution.
- **Resonance range:** resonances in every dataset cluster at 3.5–4 GHz, so the model has seen few low-frequency resonances.
- **Surrogate, not simulation:** it replaces neither full-wave simulation nor measurement. Verify any candidate design in a solver.

---

## Citation

The letter is under review. Citation details will be added if it is accepted. Please add a license file before reusing the code.
