| id | measured | verdict |
|---|---|---|
| T-S1 | grid_best=(B=16,act=relu), pilot_best=(B=16,act=relu), per_act_best_B={'relu': 16, 'sigmoid': 16, 'tanh': 16} | PASS |
| T-S2 | selected=[('ga', 0.9678853104273071, 0.9660163393208414, 0.001160287629899148), ('bo', 0.9678853104273071, 0.9660163393208414, 0.001160287629899148)], top5_overlap_seed0_vs_mean=3/5 | PASS |
| T-S3 | ga_gap=0.003945, bo_gap=0.003945 | PASS |
| T-S4 | ga_final_vs_val=1.000000/0.967885, bo_final_vs_val=1.000000/0.967885, canonical_test_gap=0.000000, repeat_rows=20, repeat_max_abs(test-val)=0.008583 | PASS |
| T-S5 | C1_bo30_vs_rand30=nan>=0.96356193; C2_ga30_vs_rand30=0.96330355>=0.96356193; C3_first_ga_over_rand=4; C4_bo_final_vs_ga_final@28=0.96678867>=0.96330355; failing=['C1', 'C2'] | NOT HELD |
| T-S6 | not run by amendment A14 (time) | NOT RUN |
| T-S7 | clause_a_all=True, clause_b_all=True, clause_c_relu=True, relu_best_lr=1.0, relu_best_B=16 | PASS |
| T-S8 | sigmoid128_delta=0.05177509, tanh512_delta=0.03804004, clauses=(True,True) | PASS |
