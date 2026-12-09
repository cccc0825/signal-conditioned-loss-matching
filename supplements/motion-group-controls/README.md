# Motion grouping in loss-matched dictionary selection

This supplement tests how the assignment of samples to motion groups affects a 256-point dictionary for robot inverse dynamics. It uses the same four previously evaluated MELFA recordings and shared predictor as the original paper. The internal analysis plan was frozen before running the additional randomized controls. See the [dated plan](PLAN.md) and [execution record](run/status.json).

## Experiment and results

Each trial selects a dictionary from 3,531 candidate samples from seven training recordings, refits kernel ridge regression, and predicts torque on 1,706 samples from the four evaluation recordings. Each recording contributes equally to the reported mean normalized mean squared error (NMSE). Lower NMSE is better. The original motion groups achieved 0.228874. The original single global shuffle scored 0.230009. Among 999 additional global shuffles, 59 matched or improved on that single shuffle.

| Training intervention | Mean NMSE | SD across draws | Central 95% of draws | Draws with higher NMSE than the motion groups |
|---|---:|---:|---:|---:|
| G. Shuffle membership across the candidate pool and refit group weights | 0.238913 | 0.005863 | 0.228401–0.251599 | 960/999 |
| C. Circularly shift membership within each training recording and refit group weights | 0.238375 | 0.005500 | 0.228399–0.249909 | 966/999 |
| W. Shuffle the original fitted sample weights using the G permutations | 0.238259 | 0.005843 | 0.226680–0.250724 | 949/999 |

All three control means exceeded the original grouping's NMSE on each recording. The recording with amplitude 1.4 and seed 0 contributed about 60–63% of the summed differences. Residual-only weights and fixed weights scored 0.232519 and 0.230780. The results characterize motion grouping against the specified controls at this operating point.

Each draw reuses the four evaluation recordings. The ranges describe variation across draws. The counts summarize the observed ranks. Circular shifts preserve cyclic order among sampled training rows, including across gaps in source trajectories. G and W use the same permutations. These design choices and the use of one robot limit inference about other recordings, groupings, robots and dictionary sizes.

## Reproduce

Run the commands below in this directory using Python 3.12 on macOS or Linux. The recorded run used Python 3.12.16 and NumPy 2.3.5. Allow about 1 GB of available memory and 300 MB of disk space beyond the Python environment. Use fresh output directories for each replay.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5
shasum -a 256 -c SHA256SUMS
.venv/bin/python experiment.py replay_smoke --smoke
.venv/bin/python experiment.py replay
.venv/bin/python analyze.py replay
.venv/bin/python -B check.py replay
```

The complete replay writes `replay/predictions.npy` (245,418,464 bytes). It contains every predicted joint torque in standardized units, with dimensions (3 control arms, 999 trials, 1,706 evaluation rows, 6 joints). To compare it byte for byte with the archived array on the recorded numerical platform, run the command below. The archive digest is public. The array is generated on downloaders' machines to keep the repository small.

```sh
(cd replay && shasum -a 256 -c ../predictions.sha256)
```

Different BLAS libraries can change floating-point results. The scripts check stored inputs, reproduce the five reference dictionaries, and rederive all per-record errors from the predicted torques. The independent `check.py` also reconstructs all seven pilot folds and checks the first, middle and last trial of each arm. [Run status](run/status.json) records time and machine resources.

## Files

- `inputs/` holds the processed training and evaluation arrays, the original out-of-fold pilot errors and fold assignments, the fitted target, the five reference dictionaries and the frozen parameter choices. `inputs.json` maps inputs to hashes and paths in the original experiment. `check.py` independently checks the pilot fold file's hash.
- `run/metrics.csv` contains all five reference configurations and 2,997 control trials, with equal-record and per-record NMSE and physical torque RMSE (Nm). [Recording order](run/design.json) specifies the order of the columns.
- `run/indices.npy` contains the full selection for every control trial, ordered by arm (G, C, W) and then seed. `run/*.npz` contains the five reference predictions and their selected dictionaries. `run/summary.json` includes per-record and leave-one-record-out differences, counts and empirical quantiles.
- `smoke/` preserves the preliminary reference checks. The four `.log` files record the original executions. `frozen.sha256` records the pre-run hashes of the protocol, input manifest and experiment implementation. `SHA256SUMS` covers every distributed supplement file except the manifest itself.

## Data source and reuse

Giulio Giacomuzzo, Ruggero Carli, Diego Romeres and Alberto Dalla Libera, *Robot Inverse Dynamics Dataset* (LIP4RID), Mitsubishi Electric Research Laboratories, 2024. Adaptations include choosing MELFA trajectories, splitting by recording, taking every tenth row, standardizing from training data, computing local features and cross-record predictions, and generating the control results. The source data and adapted numerical artifacts are distributed under Creative Commons Attribution–ShareAlike 4.0 International. [Dataset DOI](https://doi.org/10.5281/zenodo.12516500) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Repository notices](../../THIRD_PARTY_NOTICES.md).
