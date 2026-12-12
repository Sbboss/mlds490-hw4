# CP0 Data Report

## Array shapes, dtypes, ranges

| array | shape | dtype | min | max |
|---|---:|---|---:|---:|
| train_X | (9517, 28, 28) | float32 | 0 | 1 |
| train_y | (9517,) | int64 | 0 | 9 |
| test_X | (1049, 28, 28) | float32 | 0 | 1 |
| test_y | (1049,) | int64 | 0 | 9 |

- Image layout: `28x28`
- Mean pixel value (train_X): `0.960970`
- Background estimate by exact-match frequency: value `0.0` fraction `0.008165`, value `1.0` fraction `0.879496` -> dominant background `1.0`

## Dataset sizes and class counts

- n_train: `9517`
- n_test: `1049`
- Majority-class rate in test: `0.112488`
- Class count plot: `figures/class_counts.png`

| class | train_count | test_count |
|---:|---:|---:|
| 0 | 999 | 103 |
| 1 | 1094 | 114 |
| 2 | 904 | 118 |
| 3 | 1015 | 101 |
| 4 | 897 | 100 |
| 5 | 819 | 85 |
| 6 | 907 | 105 |
| 7 | 997 | 114 |
| 8 | 930 | 115 |
| 9 | 955 | 94 |

## Duplicate and overlap analysis

- Train unique images: `9497`
- Train duplicate groups (hash count > 1): `20`
- Train duplicate extra samples (n - unique): `20`
- Train duplicate pairs: `20`
- Train/Test unique-overlap image hashes: `5`
- Train/Test overlap pairs: `5`
- Train samples with image present in test: `5`
- Test samples with image present in train: `5`

## Stratified 80/20 split (seed=0)

- train split size: `7613`
- val split size: `1904`
- disjoint train/val: `True`
- split indices file: `results/split_indices.json`
- SHA-256(train_indices int64 bytes): `07ec379688e38b54cfba4f7c0be00440feebe25e0bec8663cf2158dc3f87afc3`
- SHA-256(val_indices int64 bytes): `21624ce94e316dcc34040271d6675f7d86c133bebf47306927411781a09a3150`

## Hardware and device policy

- CPU cores: `48`
- GPU available: `True`
- GPU name: `NVIDIA RTX PRO 5000 Blackwell`
- Device probe lr (temporary for CP0 timing only): `0.03`
- Device probe (B=128, relu, seed=0): CPU `11.223s` / `22` epochs
- Device probe (B=128, relu, seed=0): GPU `1.343s` / `18` epochs
- Selected device for CP0 timing: `cuda`

## Timing probe (full fitness eval to convergence rule)

| activation | B | seconds | epochs_run | best_epoch | best_f1 | converged |
|---|---:|---:|---:|---:|---:|---:|
| relu | 16 | 7.399 | 27 | 22 | 0.864186 | True |
| relu | 1024 | 0.913 | 23 | 18 | 0.527272 | True |
| sigmoid | 16 | 9.321 | 36 | 31 | 0.884823 | True |
| sigmoid | 1024 | 0.350 | 6 | 1 | 0.044906 | True |
| tanh | 16 | 10.736 | 39 | 34 | 0.916636 | True |
| tanh | 1024 | 0.799 | 24 | 19 | 0.624975 | True |

- Timing CSV: `results/timing_probe_cp0.csv`
- B=1024 > n_train_split (7613): `False`
