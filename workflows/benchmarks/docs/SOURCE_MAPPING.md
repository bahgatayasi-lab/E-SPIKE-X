# Source-to-implementation map: v0.6

## Scope and attribution
These are **clean-room research adaptations**, not downloaded author implementations,
not exact replications of published scores, and not proof of state-of-the-art performance.
The sources were read from the supplied full papers. No licensed author repository was
obtained for either complete solar model during this preparation. Publisher metadata and
search results were checked separately; access to publisher full-text pages was restricted.
The source PDFs and figures are not redistributed in this software package.

### 1. Liu et al. (2023): TMMF-adapted
Jingxuan Liu, Haixiang Zang, Lilin Cheng, Tao Ding, Zhinong Wei, Guoqiang Sun.
*A Transformer-based multimodal-learning framework using sky images for ultra-short-term
solar irradiance forecasting.* Applied Energy 342, 121160.
DOI: 10.1016/j.apenergy.2023.121160.

| Source component | Source location | Implemented here | Adaptation / boundary |
|---|---|---|---|
| Historical GHI and empirical clear-sky histories | Section 2.1, Eq. 1; Section 2.2.4 | Measured GHI at t-60,-30,-20,-10,0 and deterministic clear GHI at those times | Five existing irregular lags, not a fabricated nine-step measured sequence; four current cloud fractions appended to each token to retain common numeric information |
| Sparse query ranking | Eqs. 3-5 | Multihead max-minus-mean query scoring, top-u queries, uniform mean-V context for others | Full-key scoring at short sequence length; no sampled-key implementation or O(L log L) claim; c=2 is an explicit chosen configuration |
| Distilling | Eq. 6, Section 2.2.4 | Conv1d, ELU, MaxPool, two stages with strides 1 then 2 | Explicit residual/FFN and feature-axis LayerNorm implementation; not an exact reconstruction of ambiguous axis descriptions |
| Relative positional encoding | Eq. 7 | Sin/cos encoding with base 2*5 | Positions use actual lag spacing in 10-minute units (-6,-3,-2,-1,0) |
| Optical flow | Section 2.3 and Appendix B | Farneback x/y displacement from adjacent original history frames | Computed on already cached 64x64 grayscale; not raw-resolution flow, no fisheye rectification; OpenCV settings fixed and recorded |
| Vision Transformer | Eqs. 9-12 | Per-frame 8x8 flow patch projection; two pre-LN Transformer blocks; learned spatial and frame positions | Width 128, 8 heads, FFN 512, dropout 0.1, nine flow maps; these chosen hyperparameters are not claimed to be the paper's optimum |
| Cross-modal fusion | Section 2.4 | Both optical-to-history and history-to-optical attention, concatenate outputs | Explicit residual+FFN wrapper, one bidirectional fusion stage |
| Generative decoder | Section 2.5 | Historical start tokens plus learned future placeholders, causal target mask and cross-attention to fused memory | Four nonuniform forecast positions 10/20/30/60 instead of original contiguous forecast task; two decoder layers, no future observations supplied |
| Clear-sky model | Appendix A | Existing v0.3 Haurwitz reference | Deliberate substitution; calculated only from timestamps/location/fixed constants. No future measured meteorology |
| Objective and training | Section 3.3 | Common E-SPIKE-X weighted standardized-target Smooth-L1, AdamW, up to 80 epochs | Paper uses MSE and Adam with different schedule/budget. This is a controlled-harness adaptation, not a native-optimizer reproduction |

The complete architecture's four defining paths are retained (sparse history encoding,
flow-ViT, bidirectional fusion, decoder). It must be called **TMMF-adapted** in tables.
A generic self-attention regressor alone must not be labelled TMMF. No trained-model
accuracy claim is made until full runs are returned. A native-objective sensitivity
experiment and stronger/current external baselines may still be warranted.

### 2. Jonathan et al. (2024): WA-CNN-adapted
Anto Leoba Jonathan et al. *Enhancing Sola Forecasting Accuracy: A Fusion of Sky Images
and Meteorological Data with Channel-Wise Attention.* 2024 IEEE/IAS Industrial and
Commercial Power System Asia (I&CPS Asia), pp. 427-432.
DOI: 10.1109/ICPSASIA61913.2024.10761166.
(The title spelling "Sola" follows the supplied paper.)

| Source component | Source location | Implemented here | Adaptation / boundary |
|---|---|---|---|
| Five CNN blocks | Figures 1-2, Section III.A | Two 3x3 ReLU convolutions per block, channels 32/64/128/256/512, max pooling | Same padding and pool size 2 are explicit reconstruction choices |
| Repeated channel attention | Figure 1; Section III.B, Eqs. 5-6 | Global average pooling, two 1x1 maps with ReLU and sigmoid, multiply; repeated twice | Gates placed on final feature map; hidden width C; no unreported multiscale merge is asserted |
| Numeric extractor | Section III.C | Two 512-unit ReLU layers | Nine common features instead of time/temperature/wind/cloud/GHI inputs in the paper |
| Visual dense block | Figures 1-2; training description on p. 431 | Flatten, dropout 0.5, dense 512, ReLU, dropout 0.5 | Dense width 512 is a declared reconstruction choice where the source does not fix it |
| Input image | Section IV.A | Latest available RGB frame at 64x64 | Original used 256x256 and a circular mask; cache resolution and no extra mask deliberately retained for this comparison. It is a single-frame baseline, not a temporal model |
| Forecast head | Section II/III | Four linear outputs at 10/20/30/60 min | Original scalar 10-minute task |
| Objective and training | Eq. 2, Section IV.B | Shared weighted Smooth-L1/AdamW harness | Source describes MAE/Adam. Numeric features/scalers, periods, tuning budget and horizon set are adapted |

## Fairness boundaries
- Exactly the same sample IDs, measured numeric information, chronological partitions,
  training-only scalers and three seeds are used. Architectural use of image history differs:
  WA-CNN uses the latest frame; TMMF uses the ten-frame window to produce nine flow maps.
- TMMF additionally uses a deterministic timestamp-derived clear-sky curve, explicitly
  disclosed. This is not an extra observed sensor stream, but is a model-specific prior.
- These baselines are not parameter-matched to E-SPIKE-X. Parameter counts are exported.
- Two learning rates (0.001 and 0.0003) per external family, all three seeds, are fixed
  before fitting. Select on mean validation RMSE over seeds and horizons; do not select
  a winning seed, horizon, or model using test scores.
- All candidate validation histories are retained. Only selected external configurations
  and both declared gate conditions are evaluated on the retrospective test.
- Historical test data have already influenced development. A fresh locked period/site
  remains necessary for independent confirmation. An adapter's failure cannot refute
  the full original published method.
