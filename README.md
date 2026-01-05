# seer-survival

Generative–Discriminative Survival Modeling on SEER Breast Cancer Data

## Overview
This repository contains the code used in a study on robust survival prediction from structured clinical data using a generative–discriminative framework. The proposed approach combines conditional variational autoencoders (CVAEs) for representation learning with rank-consistent, out-of-fold stacked survival models.

Experiments are conducted on the SEER breast cancer cohort and demonstrate that improving representation stability and information quality yields stronger generalization than increasing model complexity.

## Key Contributions
- Conditional generative survival representation learning via CVAE
- Strict out-of-fold, rank-aligned survival stacking
- XGBoost-based survival meta-model without decision-tree leakage
- Generative AI–based information expansion without synthetic labels
- Rigorous negative-result analysis of MoE and boosted ensembles

## Main Scripts
- `Scripts/tier1/surv_generative_cvae.py`  
  Conditional variational autoencoder for survival representation learning.

- `Scripts/tier1_4_Gen/surv_cvae_tier1Cpp_ranklinear_genai_xgbstack.py`  
  Tier 1.4 generative XGBStack survival model (final model used in the paper).

- `Scripts/tier1_4_Gen/run_tier1_4_multiseed.py`  
  Multi-seed experiment driver with strict out-of-fold evaluation.

## Reproducibility
All reported results were obtained using:
- 5-fold cross-validation
- Strict out-of-fold stacking
- Held-out test evaluation
- Concordance index (C-index) as the primary metric

The exact version of the code used in the paper is tagged as:

