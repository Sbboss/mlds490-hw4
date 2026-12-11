# Predictions (pre-registered before CP1 runs)

T-C1: On GPU with deterministic settings, same `(B=128, act=relu, seed=0)` run twice in one process and in two separate processes gives bit-identical `best_f1` and identical `best_epoch`.
T-C2: Custom macro-F1 equals `sklearn.metrics.f1_score(..., average="macro", zero_division=0)` on all 1000 random cases and the hand-worked toy example.
T-C3: Fitness is bit-identical after perturbing `test_X`/`test_y`; split indices are disjoint and split hashes are stable.
T-C4: With shuffled training labels, validation macro-F1 is below `0.15` and near majority-class macro-F1.
T-C5: Tiny overfit (100 samples, relu, chosen lr) reaches training macro-F1 `>= 0.99`.
T-C6: Steps per epoch equal `ceil(n/B)` for `B in {16, 100, 1024, n, n+1}` with last partial batch included.
T-C7: PyTorch forward outputs for `relu`, `sigmoid`, and `tanh` match a NumPy forward pass with the same weights and biases (within float tolerance).
T-C8: Old stopping rule fails on the synthetic sequence (stops before rise); new A2 rule does not stop before the rise and satisfies boundary cases (exact `min_delta`, plateau, late improvement before patience).

T-A3a: Mean best validation F1 of `inverted` preprocessing is at least `0.02` higher than `raw`.
T-A3b: Best lr for `inverted` preprocessing is `>= 0.1`.
T-A3c: With chosen `(preprocessing, lr)`, sigmoid at `B=1024` reaches validation F1 `> 0.5` within `MAX_EPOCHS=300`, or else is flagged `suspicious_plateau`.

T-S1 (pre-registration before grid): Grid best cell has `B <= 64`, and for at least 2/3 activations the best `B` is at or near the lower boundary.
T-S1 (detail from frozen 9-cell, pre-grid): best grid cell uses `B=16` (possibly `32` as close second), and activation ranking is likely `relu` first, then `tanh`/`sigmoid`.

T-C4b (post hoc): Under the random-prediction null (2000 repeats, max macro-F1 over the same epoch count as the shuffled-label run), the observed shuffled-label best F1 from T-C4 falls inside the 95% null band.

T-G1: Roulette empirical frequencies match target probabilities (chi-square p > 0.01), with all-zero fitness using uniform fallback.
T-G2: One-point crossover uses only cuts in `1..L-1`, cut distribution is uniform, and p_c=0 returns parent copies.
T-G3: Age-based invariants hold over full runs (no survivor age >= A_max, survivor ages increase by 1, population size fixed to N).
T-G4: All 4096 chromosomes decode to valid `(B, activation)` after repair; invalid code 3 never survives repair.
T-G5: On synthetic known-optimum fitness, GA finds the global optimum in at least 8/10 seeds; on flat/deceptive fitness it degrades toward random behavior.
T-G6: With p_c=0 and p_m=0 no new genotypes appear; with constant fitness the age distribution follows the age-selection dynamics.
T-G7: Invalid activation code chromosomes never enter stored populations; repair count is nonzero but all retained genotypes are valid.
T-G8: Same seed gives identical per-generation logs; different seeds differ.
T-G9: GA median best-validation-F1 at equal unique-evaluation budget is at least random-search median (or within noise if not better).
T-G10: NOT RUN (time) if not all CP4 work is complete; prediction if run: moderate mutation (`1/L`) converges faster than `0.5/L` and `2/L`.
T-G11: Last-generation best and best-ever differ in at least one of 10 seeds due to age-based removal.

T-B1: On synthetic mixed-space objective, BO reaches within 1% of optimum in at least 8/10 seeds, with failures concentrated near categorical discontinuities.
T-B2: Encoding from pbounds gives near 1/3 activation mass each, and rounded B stays in [16, 1024].
T-B3: Duplicate rounded `(B, act)` probes appear in later BO iterations; canonical run has at least one duplicate call.
T-B4: BO median best-validation-F1 at equal unique-evaluation budget is at least random-search median.
T-B5: Same random_state yields identical probe sequence and best-so-far path; different random_state changes at least one probe.
T-B6: Saved BO progress log max target equals max fitness in eval CSV for canonical run.
T-B7: NOT RUN (time) if not all CP4 work is complete; prediction if run: larger kappa explores more and improves early robustness but may reduce final best under fixed 30-call budget.

T-S2: Fixed-seed ranking among top cells differs from multi-seed means for at least one pair, showing nontrivial seed noise.
T-S3: Test F1 of selected configs is within about 0.01 to 0.02 absolute of their validation F1; sign may be slightly lower on test.
T-S4: Final-retrain training F1 curves rise overall and final train F1 is at least search-time validation F1 for each selected method.
T-S5: BO best-so-far curve leads early; GA catches up by later unique-evaluation counts; random search trails median.
T-S6: NOT RUN (time) if not all CP4 work is complete; prediction if run: activation effect is not fully separable from B but relu/tanh dominate sigmoid at low B.
T-S7: NOT RUN (time) if not all CP4 work is complete; prediction if run: scaling lr with sqrt(B/128) reduces but does not fully remove the small-B advantage.

## Post-CP4 Audit Addendum (appended; prior predictions unchanged)

T-S7 (lr confound, required rerun): On grid `B in {16,64,256,1024}` x activations `{relu,sigmoid,tanh}` x `lr in {0.3,1.0,3.0}` x seeds `{0,1,2}` with frozen convergence rule: (a) for each activation, best-lr F1 at `B=1024` exceeds its `lr=0.3` F1 by at least `0.02`; (b) for each activation, the `B=16` vs `B=1024` gap at best lr is smaller than at `lr=0.3`; (c) for relu, best B at its best lr is still `<=64`.
T-S8 (post hoc diagnostic): With PATIENCE=40, MIN_EPOCHS=30, MAX_EPOCHS=300 on cells `sigmoid B in {96,128,256,1024}`, `tanh B in {384,512,768}`, and `relu B=1024`, 5 seeds each, the mean F1 for `sigmoid B=128` and `tanh B=512` each increases by at least `0.02` vs frozen-rule means.
T-G9 (re-test strict): At 30 unique evaluations and repeats median, GA best-so-far is `>=` random-search best-so-far (strict clause).
T-B4 (re-test strict): At 30 unique evaluations and repeats median, BO best-so-far is `>=` random-search best-so-far (strict clause).
T-S5 clause C1: BO median at 30 unique evaluations is `>=` random median.
T-S5 clause C2: GA median at 30 unique evaluations is `>=` random median.
T-S5 clause C3: There exists an evaluation index where GA median first exceeds random median.
T-S5 clause C4: At final compared budget, BO median is `>=` GA median.

