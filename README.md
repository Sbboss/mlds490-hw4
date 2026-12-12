# MLDS 490, Assignment 4: AutoML (genetic algorithm and Bayesian optimization)

Tunes the mini-batch size B (16 to 1024) and the hidden activation (ReLU, sigmoid, tanh) of a small
MLP on a digits-only FEMNIST subset, with a genetic algorithm written from scratch and with
Bayesian optimization (`bayes_opt` 3.4.0). The black box is the validation macro-F1 at convergence.

## Layout

| path | content |
|---|---|
| `core/` | data loading, model, training and stopping rule, macro-F1, cached objective |
| `ga/` | genetic algorithm (roulette, one-point crossover, age-based selection) |
| `scripts/` | grid, GA, BO, random search, final retrain, diagnostics, figures |
| `validation/` | pre-registered predictions and the test runners |
| `results/` | CSV and JSON outputs of every run |
| `figures/` | plots used in the report |
| `validation_summary.md` | one verdict per test (PASS, NOT HELD, NOT RUN) |

## Data

The dataset is not in this repo. `scripts/make_digits_from_hw3.py` builds `Assignment4-data/`
(`train_X.npy`, `train_y.npy`, `test_X.npy`, `test_y.npy`) from the HW3 files placed in
`Assignment3-data/`: it keeps labels 0 to 9. Result: 9,517 train and 1,049 test images.
Train is split 80/20 (seed 0) into 7,613 train and 1,904 validation images. The test set is only
used for the final numbers.

## Run

```
pip install -r requirements.txt
python scripts/make_digits_from_hw3.py
python scripts/lr_pilot.py            # picks pixel convention and learning rate on validation data
python scripts/run_grid.py            # ground truth: 13 B values x 3 activations x 5 seeds
python scripts/run_ga.py --seed 0     # Part 1
python scripts/run_bo.py --random-state 0   # Part 2
python scripts/final_train.py         # retrain on train+val, test macro-F1, training curves
python scripts/run_random.py         # random-search baseline
python scripts/run_repeats.py         # GA and BO repeats
python scripts/eval_repeats_test.py   # test F1 of each repeat
python scripts/run_ts7_lrf_confound.py        # learning-rate check
python scripts/run_ts8_patience_diagnostic.py # stopping-rule check
python validation/run_core_tests.py
python validation/run_ga_tests.py
python validation/run_bo_tests.py
python validation/run_system_tests.py
python scripts/make_report_figures.py
```

A CUDA GPU is assumed (`--device cpu` works but is about 8 times slower). Training is
deterministic for a given seed on one machine; numbers can differ in the last digits across
machines.

## Results (canonical runs)

| | GA | BO |
|---|---|---|
| best vector | B=18, relu | B=18, relu |
| validation macro-F1 | 0.9679 | 0.9679 |
| test macro-F1 | 0.9718 | 0.9718 |
| distinct trainings | 145 | 29 |

Grid best (5-seed mean): B=16, relu, 0.9646. Learning rate is fixed at 0.3 and was not tuned with B;
`results/ts7_lr_confound_summary.csv` shows that larger batches improve a lot at higher rates.

## Honest notes

* Predictions are in `validation/predictions.md`, committed before the runs; additions are appended.
* Not held: T-C4, T-G9, T-S5. Not run (time): T-G10, T-B7, T-S6. See `validation_summary.md`.
* Full evaluation curves exist for 5 GA and 5 BO runs; final configurations and test scores exist for 10 of each.
* The random-search baseline in the budget race samples only the 39 grid cells.
