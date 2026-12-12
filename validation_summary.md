# Validation Summary

| suite | PASS | NOT HELD | NOT RUN |
|---|---:|---:|---:|
| core (T-C1..T-C8 + T-C4b) | 8 | 1 | 0 |
| ga (T-G1..T-G11) | 9 | 1 | 1 |
| bo (T-B1..T-B7) | 6 | 0 | 1 |
| system (T-S1..T-S7) | 6 | 1 | 1 |

## core (T-C1..T-C8 + T-C4b)

| id | what | prediction | measured | verdict |
|---|---|---|---|---|
| T-C1 | GPU determinism (same and cross process) | bit-identical for same seed, different for different seeds | same_proc=True, cross_proc=True, diff_seed=True, f1=0.95064090/0.95064090/0.94790860 | PASS |
| T-C2 | macro-F1 implementation vs sklearn and hand example | exact match | max_abs_diff=0.000e+00, hand_diff=0.000e+00 | PASS |
| T-C3 | no test leakage and split stability | fitness unchanged under test perturbation | fitness_baseline=0.95064090, fitness_perturbed=0.95064090, disjoint=True, hash_stable=True | PASS |
| T-C4 | shuffled-label leakage control | validation F1 < 0.15 and near majority baseline | best_f1=0.11136616, majority_f1=0.02063118 | NOT HELD |
| T-C5 | tiny overfit on 100 samples | training macro-F1 >= 0.99 | final_train_f1=1.00000000, epochs=500 | PASS |
| T-C6 | steps per epoch equals ceil(n/B) | all tested B values match ceil(n/B) | B=16:obs=476,exp=476; B=100:obs=77,exp=77; B=1024:obs=8,exp=8; B=7613:obs=1,exp=1; B=7614:obs=1,exp=1 | PASS |
| T-C7 | activation wiring vs NumPy forward | outputs match within float tolerance | max_abs_error=1.788e-07 | PASS |
| T-C8 | convergence logic synthetic fail-before/pass-after | old rule fails before rise; new rule passes boundary cases | old_stop=6, new_stop=30, exact_delta_stop=5, late_stop=7, plateau_stop=4 | PASS |
| T-C4b (post hoc) | null simulation for shuffled-label max-over-epochs macro-F1 | observed shuffled-label best F1 is inside the 95% null band | observed=0.11136616, null95=[0.10775650, 0.12218474], epochs=30, repeats=2000 | PASS |

## ga (T-G1..T-G11)

| id | what | prediction | measured | verdict |
|---|---|---|---|---|
| T-G1 | roulette frequencies | chi-square p>0.01 and zero-sum fallback uniform | p_main=0.0840, p_zero=0.1829, reason_zero=uniform_fallback | PASS |
| T-G2 | one-point crossover invariants | uniform cuts in 1..L-1 and p_c=0 gives copies | cut_p=0.1006, cut_min=1, cut_max=11, p0_copy=True | PASS |
| T-G3 | age-based selection invariants | ages stay below A_max and pop size fixed | no_age_ge_amax=True, pop_size_ok=True, removal_exercised=True | PASS |
| T-G4 | decode validity across 4096 chromosomes | all valid after repair and broad B coverage | valid=True, unique_B=582, repairs=1024 | PASS |
| T-G5 | GA optimizes synthetic objective | find optimum region in >=8/10 seeds | success=10/10 | PASS |
| T-G6 | operators-off behavior | unique genotype count can only shrink | unique_sequence=[6, 3, 2, 1, 1, 1, 1, 1] | PASS |
| T-G7 | invalid chromosome repair enforcement | invalid code 3 never survives in population | repair_count=22 | PASS |
| T-G8 | GA determinism under seed control | same seed identical, different seed differs | same_seed_equal=True, diff_seed_differs=True | PASS |
| T-G9 | GA vs random on real objective | GA median >= random median at 30 unique trainings | ga_median=0.96138143 (5 runs, best-so-far at the 30th training), random_median=0.96301322 (5 runs, 39-cell sampler) | NOT HELD |
| T-G10 | GA hyperparameter sensitivity | mutation 1/L converges fastest | not run by amendment A14 (time) | NOT RUN |
| T-G11 | last-gen best vs best-ever | at least one seed differs | diff_seeds=3/10 | PASS |

## bo (T-B1..T-B7)

| id | what | prediction | measured | verdict |
|---|---|---|---|---|
| T-B1 | BO synthetic optimization | >=8/10 seeds within 1% optimum | success=10/10 | PASS |
| T-B2 | encoding distribution and bounds | 1/3 activation mass each and valid B bounds | counts=[33455, 33364, 33181], p_act=0.5575, Bmin=16, Bmax=1024 | PASS |
| T-B3 | BO duplicate rounded probes | duplicates appear late in BO | seed0_duplicates=1, mean_duplicates=2.80 | PASS |
| T-B4 | BO vs random on real objective | BO median >= random median at 30 calls | bo_median=0.96569204 (5 runs, 30 calls, at most 29 distinct trainings), random_median=0.96301322 (5 runs, 39-cell sampler) | PASS |
| T-B5 | BO reproducibility by random_state | same state same probes, different state differs | same_equal=True, diff_state_diff=True | PASS |
| T-B6 | progress log max equals probe max | same best value in log and csv/probes | max_log=0.96788530, max_probe=0.96788531 | PASS |
| T-B7 | acquisition sensitivity | kappa tradeoff exists | not run by amendment A14 (time) | NOT RUN |

## system (T-S1..T-S7)

| id | what | prediction | measured | verdict |
|---|---|---|---|---|
| T-S1 | consistency check vs pilot landscape (not independent) | grid best aligns with pilot trend and low-B optimum | grid_best=(B=16,act=relu), pilot_best=(B=16,act=relu), per_act_best_B={'relu': 16, 'sigmoid': 16, 'tanh': 16} | PASS |
| T-S2 | noise study of selected configs and top-5 ranking | nontrivial seed noise affects ranking | selected=[('ga', 0.9678853104273071, 0.9660163393208414, 0.001160287629899148), ('bo', 0.9678853104273071, 0.9660163393208414, 0.001160287629899148)], top5_overlap_seed0_vs_mean=3/5 | PASS |
| T-S3 | validation/test selection bias | test within ~1-2 points of validation | ga_gap=0.003945, bo_gap=0.003945 | PASS |
| T-S4 | final retrain sanity | final train >= search val and repeat test table is present | ga_final_vs_val=1.000000/0.967885, bo_final_vs_val=1.000000/0.967885, canonical_test_gap=0.000000, repeat_rows=20, repeat_max_abs(test-val)=0.008583 | PASS |
| T-S5 | budget race curves | all strict clauses C1..C4 hold | C1 BO@30 calls 0.96569 >= random@30 0.96301 holds; C2 GA@30 0.96138 >= random@30 0.96301 fails; C3 GA median reaches random level 0.96301 at training 31; C4 BO@28 0.96679 >= GA@28 0.96138 holds; failing=[C2] | NOT HELD |
| T-S6 | activation ablation | activation and B not fully separable | not run by amendment A14 (time) | NOT RUN |
| T-S7 | lr confound mini-grid check | B=1024 improves at higher lr and gap shrinks | clause_a_all=True, clause_b_all=True, clause_c_relu=True, relu_best_lr=1.0, relu_best_B=16 | PASS |
| T-S8 | patience diagnostic reruns | sigmoid128 and tanh512 rise by >=0.02 vs frozen rule | sigmoid128_delta=0.05177509, tanh512_delta=0.03804004, clauses=(True,True) | PASS |

## NOT HELD / NOT RUN details

- T-C4: NOT HELD (best_f1=0.11136616, majority_f1=0.02063118)
- T-G10: NOT RUN (not run by amendment A14 (time))
- T-B7: NOT RUN (not run by amendment A14 (time))
- T-G9: NOT HELD (GA median 0.96138 at 30 trainings vs random 0.96301, 5 runs each)
- T-S5: NOT HELD (clause C2: GA median at 30 trainings 0.96138 < random 0.96301)
- T-S6: NOT RUN (not run by amendment A14 (time))

