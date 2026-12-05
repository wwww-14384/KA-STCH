# KA-STCH: A Spatio-Temporal Causal Hypergraph Learning Framework with Kolmogorov–Arnold Networks

This repository is the official implementation of **KA-STCH**.

> Paper: *KA-STCH: A Spatio-Temporal Causal Hypergraph Learning Framework with Kolmogorov–Arnold Networks*.

---

## Abstract

Stock time series forecasting is hindered by three intertwined challenges: entangled spatio-temporal dynamics, spurious correlations in stock relationships, and complex nonlinear dependencies under non-stationary distributions. Existing methods struggle to address these issues jointly, leading to fragile representations and suboptimal trading decisions. To this end, we propose KA-STCH, a Spatio-Temporal Causal Hypergraph learning framework with Kolmogorov–Arnold networks. Specifically, KA-STCH tackles these challenges through three synergistic components: 1) a Spatio-Temporal Representation (STR) module that progressively captures temporal dynamics and cross-sectional spatial dependencies via sequential attention aggregation, while preserving the inherent structural patterns of financial data; 2) a Causal Hypergraph Construction (CHC) module that leverages learned hyperedges to explicitly filter out spurious links among stocks and model high-order causal dependencies beyond pairwise interactions; and 3) a KAN-enhanced Hypergraph Attention (KA-HA) module that replaces conventional fixed activations with learnable, spline-based functions to capture complex nonlinear patterns, achieving superior predictive expressiveness and adaptive refinement under dynamic market conditions. Extensive experiments on diverse real-world stock datasets demonstrate that KA-STCH consistently achieves state-of-the-art forecasting accuracy and translates this superiority into robust backtesting performance with significantly higher risk-adjusted returns, validating its practical effectiveness for portfolio management.

---

## Contributions

* We identify three critical limitations in existing stock forecasting methods—entangled spatiotemporal dynamics, spurious pairwise correlations, and inflexible activations under non-stationary distributions—and propose KA-STCH, a unified framework to address them simultaneously.
* We design a STR module that disentangles temporal and spatial dependencies via sequential attention aggregation, preserving the inherent structural patterns of financial data.
* We propose a CHC module that constructs learned hyperedges through causal attention and sparsification, enabling high-order causal dependency modeling beyond pairwise interactions.
* We introduce a KA-HA module that incorporates learnable spline-based activations into hypergraph attention, achieving adaptive nonlinear refinement under dynamic market conditions.
* Extensive experiments on real-world stock datasets demonstrate that KA-STCH achieves state-of-the-art forecasting accuracy, and backtesting results validate its practical value for portfolio management with significantly higher risk-adjusted returns.

---

## Framework Overview

<img width="865" height="451" alt="image" src="https://github.com/user-attachments/assets/49f5d4f8-7514-409a-b73d-5366bb66f13f" />


| Component | Role | Implementation |
| --- | --- | --- |
| **STR** (Spatio-Temporal Representation) | Sequentially aggregates temporal dynamics (per stock) and cross-sectional spatial dependencies (across stocks) before any relational modeling. | `KASTCH.py`: `TAttention`, `SAttention`, `SelfAttention2D_F`, `SelfAttention2D_N` |
| **CHC** (Causal Hypergraph Construction) | Builds learned hyperedges from masked causal attention and Top-K sparsification, so that spurious pairwise links are filtered and high-order relations are kept; a global-hyperedge branch models market-wide co-movement. | `Hypergraph.py`: `GenerateLocalHypergraph`, `GenerateGlobalHypergraph` |
| **KA-HA** (KAN-enhanced Hypergraph Attention) | Hypergraph message passing that produces the node-level refinement used by the prediction head. | `Hypergraph.py`: `HypergraphConvolution` |

> **Implementation status.** The spline-based (Kolmogorov–Arnold) activation described for KA-HA is **not yet included** in this release: `HypergraphConvolution` currently applies a fixed `Tanh-ReLU` activation. All results reported above were produced with that fixed activation. The KAN variant will be released together with the camera-ready code.

---

## Datasets & Model Weights 📦

All datasets and model weights are available on Google Drive:
👉 [Download Link](https://drive.google.com/drive/folders/1fh3NTVLAF3GE00iHVng7HojNcr1-W5Du?usp=sharing)

Included datasets:

* **DJIA**
* **NASDAQ 100**
* **CSI 300**

---

## How to Run KA-STCH 🚀

### 1. Download this repository

Download or clone this code repository to your local machine.

### 2. For Training and Prediction

Download one of the datasets from the Google Drive link above:

* DJIA: `djia_alpha158_alpha360.pt`
* NASDAQ100: `nas100_alpha158_alpha360.pt`
* CSI300: `csi300_alpha158_alpha360.pt`

Place the downloaded file in the same directory as the codebase.
Run the following command to train the model and make predictions (including training, validation, and test sets):

```bash
python train.py
```

### 3. For Backtesting

Download the dataset **and** its corresponding model weight from the same link:

* DJIA: `djia_alpha158_alpha360.pt` & `djia_weight.pt`
* NASDAQ100: `nas100_alpha158_alpha360.pt` & `nas100_weight.pt`
* CSI300: `csi300_alpha158_alpha360.pt` & `csi300_weight.pt`

Place the downloaded files in the same directory as the codebase.
Run the following command to perform backtesting and results:

```bash
python backtest.py
```

---



---

## Citation


```
