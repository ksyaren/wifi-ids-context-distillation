# Test-set pre-registration

**Project:** How much frame history does a lightweight Wi-Fi intrusion detector need? (AWID-CLS-R, 4 classes)
**Written:** 23 November 2026, before any neural-network model has been evaluated on the test set.
**Status:** frozen at the git commit that adds this file. The test run (`src/evaluate_test.py --test`) refuses to start unless this file, the evaluation code and the threshold file are committed and unchanged; the commit hash is written into `results/final_test/TEST_LOCK.json`.

## 1. Prior exposure of the test file (disclosure)

The official test file was touched only during data preparation (14 November 2026):

- It was preprocessed with transforms fitted on the training part only (scaler, imputation value, one-hot categories, class weights). No rows were removed.
- Class and feature distributions were inspected. Two train/test shifts were documented: fragmented frames, and the frame length and power-management pattern of Impersonation frames. No feature or preprocessing decision was changed because of them.
- One sanity-check tree model (HistGradientBoosting, single frame) was scored on the test file. All features: macro-F1 0.908. Without signal strength: 0.798. This was a shortcut check on the data, not a reported result.

No neural network, window size, architecture, hyperparameter, distillation setting, selection rule or threshold was chosen using test data. All of these were chosen on the validation split. That split is a time-blocked, stratified hold-out of the training file.

## 2. Data and protocol

- **Test data:** the full official test file, 575,643 frames (one capture of about 1,200 s).
  - Normal 530,785; Flooding 8,097; Injection 16,682; Impersonation 20,079.
  - No row removal and no subsampling.
  - SHA-256 of the processed arrays: X `0489dae47fd9e9a1…`, y `8581fba40ccaa0f9…`, segment `7b86fd54…`, episode `debc6c2a…`, time `cb16c951…`.
  - The test script checks all five hashes and refuses to run if any differs.
- **Windows:** past-only. A frame and its W−1 predecessors are used, and a window never crosses a capture-segment boundary. This is the same `data.windows` code as in training.
- **Inference:** the same code path and batch sizes as validation (`predict` in `train.py`), with mixed precision on GPU. Outputs are softmax probabilities.
- **Seeds:** every model is evaluated with all 5 seeds. No seed is dropped.

## 3. Frozen models (22 configurations × 5 seeds = 110 evaluations)

The checkpoint is the `best.pt` chosen on validation by the selection rule. The tree is not stored. It is refitted with the identical configuration and seed (no subsampling, so the fit is deterministic). Before its test predictions are used, its validation predictions must reproduce the stored ones.

| Model | Family | Window | KD | Parameters | Folder (`results/runs/`) |
|---|---|---|---|---|---|
| Tree (HGB) | Tree | 1 | no | 16,383 leaves | `E01_agac/main` |
| CNN | CNN | 1 | no | 73,156 | `E03_cnn_damitmasiz/ls01` |
| CNN + KD | CNN | 1 | yes | 73,156 | `E06_cnn_damitmali/E05b_T4_a09` |
| DNN | DNN | 1 | no | 50,884 | `E08_dnn/tek_damitmasiz` |
| DNN + KD | DNN | 1 | yes | 50,884 | `E08_dnn/tek_E05b_T4_a09` |
| LSTM | LSTM | 1 | no | 17,412 | `E10_LSTM_tekcerceve/LSTM_tekcerceve_damitmasiz` |
| LSTM + KD | LSTM | 1 | yes | 17,412 | `E10_LSTM_tekcerceve/LSTM_tekcerceve_damitmali_E05b_T4_a09` |
| TCN W4 / W8 / W32 / W64 | TCN | 4 / 8 / 32 / 64 | no | 78,852 | `E09a_TCN_pencere_izgarasi/TCN_pencere{04,08,32,64}_damitmasiz` |
| TCN W16 | TCN | 16 | no | 78,852 | `E07_tcn16/damitmasiz` |
| TCN W16 + KD | TCN | 16 | yes | 78,852 | `E07_tcn16/E05b_T4_a09` |
| LSTM W4 / W16 / W64 | LSTM | 4 / 16 / 64 | no | 86,020 | `E09b_LSTM_pencere_izgarasi/LSTM_pencere{04,16,64}_damitmasiz` |
| DNN W4 / W8 | DNN | 4 / 8 | no | 79,556 / 117,444 | `E09c_DNN_pencere_izgarasi/DNN_pencere{04,08}_damitmasiz` |
| DNN W16 | DNN | 16 | no | 193,220 | `E08_dnn/w16_damitmasiz` |
| Transformer W16 / W64 | Transformer | 16 / 64 | no | 537,476 / 543,620 | `E11_Transformer_pencere_kontrolu/Transformer_pencere{16,64}_ls0` |
| Transformer W128 | Transformer | 128 | no | 551,812 | `E05b_baglam_ls0/W128` |

**Windows chosen on validation** (rule: the smallest window whose 5-seed mean selection F1 differs from the family's best by less than the larger of the two standard deviations):

- TCN **W8**
- DNN **W4**
- LSTM **W64**
- Transformer **W64**

Excluded:

- Exploratory Transformer runs E04 (old selection rule, 1–3 seeds) and E05 (label smoothing 0.1).
- KD variants with other temperatures and weights (E06 grid). Only the setting chosen on validation (T = 4, α = 0.9, from the W128 Transformer without label smoothing) is tested.

## 4. Metrics

- **Primary: `sel_macro_f1`.** Macro-F1 over the 4 classes, using the argmax decision, on test frames whose (class, frame subtype) pair occurs in the training part.
  - This is the same objective rule used for model selection on validation. It is computed from labels and frame types only, never from predictions.
  - The excluded pairs and their frame counts are printed and stored in `TEST_LOCK.json`.
- **Co-primary, reported for every model: `macro_f1_all`.** Macro-F1 on all 575,643 test frames, for comparability with prior work.
- **Secondary:**
  - Per-class precision, recall and F1 (selection frames and all frames).
  - Binary detection rate and false-alarm rate.
  - ROC-AUC and average precision for attack vs. normal (selection frames and all frames).
  - Detection rate at 1% and 0.1% false-alarm rate.
  - False alarms on normal frames inside 1-second bins that contain attack frames (`far_under_attack`) and outside them (`far_calm`).
  - Normal deauthentication frames flagged as attacks.
  - Missed attack frames.
  - How unseen-form frames are classified.
  - Per-episode detection and median detection delay.
- **Frozen operating point (secondary):** `*_calibrated` metrics apply, per model and seed, a single P(Normal) multiplier exp(k). The multiplier was chosen on validation (`results/karsilastirma/threshold_calibration.json`, SHA-256 `9fa6774b…759f`).
  - Several k values sit at the grid edge (+5.0). They are applied as stored.
  - No threshold is tuned on test.

## 5. Pre-registered comparisons

Each comparison uses 5 seeds per model and a Welch two-sided t-test, α = 0.05. A hypothesis is **supported** only if the mean difference has the expected sign **and** p < 0.05.

- **Exclusion safeguard.** If more than 10% of the test frames of any class fall outside the selection rule (unseen class/frame-subtype pairs), a hypothesis on the primary metric counts as supported only if the difference has the same sign on all frames.
- **Reported alongside, without changing the decision:**
  - Holm-adjusted p-values over all nine hypotheses.
  - A block-bootstrap 95% interval of the difference. The test capture is cut into 10-second blocks, resampled with replacement 2,000 times (seed 0), and each model's 5-seed mean is recomputed on every resample.
  - The 5 seeds measure training variability. The bootstrap measures test-sampling variability, which is limited: the test file contains only 6 Flooding, 1 Injection and 2 Impersonation episodes.
- **Sign on all frames:** reported for every primary-metric hypothesis.

| ID | Hypothesis | A | B | Expected | Metric |
|---|---|---|---|---|---|
| H1a | Short history beats a single frame | TCN W8 | CNN | A > B | sel_macro_f1 |
| H1b | 〃 | DNN W4 | DNN | A > B | sel_macro_f1 |
| H1c | 〃 | LSTM W64 | LSTM | A > B | sel_macro_f1 |
| H2a | Fewer false alarms during attacks | TCN W8 | CNN | A < B | far_under_attack |
| H2b | 〃 | DNN W4 | DNN | A < B | far_under_attack |
| H2c | 〃 | LSTM W64 | LSTM | A < B | far_under_attack |
| H3a | Longer history helps the large model | Transformer W128 | Transformer W16 | A > B | sel_macro_f1 |
| H3b | Capacity helps at equal window | Transformer W16 | TCN W16 | A > B | sel_macro_f1 |
| H4a | Best lightweight windowed model beats the tree reference | TCN W8 | Tree (HGB) | A > B | sel_macro_f1 |

**Secondary analyses** (reported, not judged as hypotheses):

- **Distillation:** CNN, DNN, LSTM and TCN W16, each with vs. without KD. Metrics: argmax F1, frozen-threshold F1, AP and ROC-AUC. Expectation from validation: no gain in threshold-independent metrics.
- **Lightweight ranking** (exploratory): TCN W8, DNN W4 and LSTM W64.
- **Validation → test drop** for every model. A drop larger than 0.02 is flagged and analysed by class and frame subtype.
- **Signal-strength removal** (robustness; no retraining):
  - The `dbm_antsignal` column is set to its training mean for all test frames, and every model is re-scored.
  - This measures reliance on a capture-specific feature (the risk documented in §1).
- **Inference cost:** latency and throughput are measured separately with `src/benchmark_speed.py` on one machine. This measurement does not use test data.
  - Done on 23 November 2026: CPU single thread and RTX 3050 Laptop, float32.
  - Single-thread CPU latency is the reported latency. Batch-1 GPU latency was unstable between rounds, so only GPU throughput is reported.
  - The tree was not stored, so its CPU timing comes from its own training run and is not directly comparable.
- **Error structure (descriptive):**
  - Row-normalised confusion matrices, pooled over 5 seeds (`src/plot_confusion.py`), for CNN, DNN W4, TCN W8 and Transformer W128. Drawn on all frames and on selection frames.
  - Per-class recall broken down by frame subtype and by the fragmentation flag. This targets the documented Impersonation and fragmentation shift.
  - These breakdowns explain results; they are not hypotheses.
- **Known limitations, stated in advance:**
  - The unseen-episode rehearsal and the retrain-without-signal-strength experiment from the risk plan were not run. The signal-strength removal above replaces the latter without retraining.
  - The test file has few attack episodes.

## 6. Comparison with the base paper

Sadia et al. (IEEE Access, 2024) report 3 classes (no Flooding) on 313,248 of the 575,643 test frames, after removing rows. Their numbers are quoted descriptively only. We do **not** state that our models "outperform" them on a like-for-like basis.

The like-for-like baseline is our own reproduction of their CNN architecture ("CNN" above), trained and evaluated under this protocol.

## 7. Integrity rules

- **Single run.** The test run is executed once. If interrupted, it may resume only with identical code, model list, threshold file and this document (enforced by `TEST_LOCK.json`). After completion the script refuses to run again. Tables can be regenerated from stored predictions with `--summarize`.
- **Rehearsal first.** Before the test, `--rehearsal` runs the identical pipeline on validation for all 110 evaluations. It must reproduce the stored validation predictions: argmax agreement ≥ 0.9995 and selection-F1 difference ≤ 0.0005 per run.
  - The first rehearsal (23 November 2026, RTX 3050 Laptop) passed 110/110 with agreement 1.000000, including the refitted tree.
  - It is repeated with the final evaluation code before the test.
- **After seeing test results:**
  - No model, seed, threshold, window, metric or hypothesis is changed.
  - If a code bug is found, it is fixed, the test is re-run, and both the bug and the re-run are disclosed in the paper and the log.
  - Any new idea is labelled as post-hoc.
- **Code fingerprints** (SHA-256, first 16 characters) at the time of writing:

  | File | SHA-256 |
  |---|---|
  | `src/evaluate_test.py` | `b22e98daccaa8709` |
  | `src/train.py` | `6359d9d2815a01b4` |
  | `src/models.py` | `317b864a1d9ed2d4` |
  | `src/data.py` | `1d80141af0632704` |
  | `src/metrics.py` | `acaf4f2aef62eb60` |
  | `src/common.py` | `5c7a7598b5cfdd13` |
  | `src/run_tree.py` | `ce05eb94401386ee` |
  | `results/karsilastirma/threshold_calibration.json` | `9fa6774b082024af` |

  The full hashes and the git commit are recorded automatically in `rehearsal_report.json` and `TEST_LOCK.json`.

## 8. Amendment (24 November 2026, before the test run and before any E13 training): unseen-episode generalisation and complexity

Added after the advisor's review. Neither addition uses the test file or changes any frozen test model.

**E13 — generalisation to unseen attack episodes (training file only).**

- **Why.** The validation split takes the last 15% of time blocks, so validation frames come from the same attack episodes as training frames. Validation therefore measures generalisation to the continuation of a seen episode, not to a new one.
- **Folds.** Attack episodes of the training file are grouped; episodes whose time spans overlap or come within 5 s of each other form one group. The groups are split into two fixed folds (`src/make_episode_folds.py`, `results/E13_gorulmemis_epizot/folds.json`):
  - Fold A: Flooding ep0, ep1, ep5, ep7; Injection ep0; Impersonation ep1, ep2.
  - Fold B: Flooding ep2, ep3, ep4, ep6; Injection ep1; Impersonation ep0.
- **Held-out frames.** In each fold, every frame within ±5 s of a held-out group (including normal traffic) is removed from training and validation and used only for evaluation.
  - Split files: SHA-256 `3d5494a5…` (A) and `dd3e9b12…` (B).
  - Fold B leaves only 2,576 Impersonation and 9,573 Flooding training frames. This is a deliberately hard setting.
- **Models.** CNN, TCN W8, DNN, DNN W4, LSTM and LSTM W64, each with 5 seeds per fold (60 runs). Every setting is identical to the frozen model's configuration except the split file. The tree is refitted per fold with the rule of `run_tree.py`. Best epoch and tree count are chosen on each fold's remaining validation frames only.
- **Metric.**
  - Primary: `sel_macro_f1` on held-out frames. Pairs are excluded relative to that fold's training part, and the same >10% exclusion safeguard applies.
  - Unit: one value per seed, the mean of folds A and B.
  - Test: Welch two-sided, α = 0.05, expected sign required. Holm-adjusted p values are reported.
- **Hypotheses.**

  | ID | A | B | Expected | Metric |
  |---|---|---|---|---|
  | H5a | TCN W8 | CNN | A > B | sel_macro_f1 |
  | H5b | DNN W4 | DNN | A > B | sel_macro_f1 |
  | H5c | LSTM W64 | LSTM | A > B | sel_macro_f1 |
  | H6a | TCN W8 | CNN | A < B | far_under_attack |
  | H6b | DNN W4 | DNN | A < B | far_under_attack |
  | H6c | LSTM W64 | LSTM | A < B | far_under_attack |
  | H5d | TCN W8 | Tree (HGB) | A > B | sel_macro_f1 |

- **Also reported, descriptive:**
  - The drop from same-episode validation to unseen episodes, per model.
  - Per-class results and per-episode detection and delay.
- **Code.** `src/train.py` gained only an optional split-file override, guarded by a SHA-256 check. It is not part of the test lock, and the frozen test models are unaffected. Evaluation script: `src/evaluate_heldout_episodes.py`.

**Computational complexity (reported, no hypothesis).**

- `src/complexity.py` reports, per decision (one new frame, batch 1):
  - floating-point operations, counted by PyTorch's FLOP counter (LSTM analytically);
  - parameters and size;
  - the input buffer that must be kept;
  - the measured single-thread CPU latency and throughput, with the real-time margin at the dataset's mean rate of 499 frames/s.
- FLOPs per decision, with the real-time margin at 499 frames/s in parentheses:

  | Model | MFLOPs per decision |
  |---|---|
  | DNN W4 | 0.16 (×1,222) |
  | TCN W8 | 1.08 (×87) |
  | LSTM W64 | 10.8 (×17) |
  | Transformer W128 | 169 (×0.4, i.e. not real-time on one core) |
