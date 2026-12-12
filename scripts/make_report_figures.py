"""Figures used in the report (reads results/, writes figures/). Run from the repo root."""
import csv, json, math, collections, os
os.makedirs("figures", exist_ok=True)
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

R = "results/"
O = "figures/"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "figure.dpi": 200, "savefig.dpi": 200, "axes.grid": True, "grid.alpha": 0.25})
def rows(p): return list(csv.DictReader(open(R + p)))
ACTS = ["relu", "sigmoid", "tanh"]
BV = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]

# ---- grid
g = rows("grid_truth.csv")
grid = {(r["activation"], int(r["B"])): float(r["mean_fitness"]) for r in g}
grid0 = {(r["activation"], int(r["B"])): float(r["fit_seed0"]) for r in g}
M = np.array([[grid[(a, b)] for b in BV] for a in ACTS])
fig, ax = plt.subplots(figsize=(6.5, 1.7))
im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=0.88, vmax=0.966)
for i in range(3):
    for j in range(len(BV)):
        v = M[i, j]
        ax.text(j, i, f"{v:.3f}"[1:], ha="center", va="center", fontsize=6.8,
                color="white" if v < 0.935 else "black")
ax.set_xticks(range(len(BV))); ax.set_xticklabels(BV); ax.set_yticks(range(3)); ax.set_yticklabels(ACTS)
ax.set_xlabel("batch size B"); ax.grid(False)
cb = fig.colorbar(im, ax=ax, pad=0.01); cb.set_label("mean val F1", fontsize=7.5)
fig.tight_layout(); fig.savefig(O + "grid_heatmap.png", bbox_inches="tight", pad_inches=0.05); plt.close(fig)

# ---- GA fitness curve + final train (two panels)
gl = rows("ga_generation_log_seed0.csv")
gen = [int(r["generation"]) for r in gl]
avg = [float(r["avg_fitness"]) for r in gl]; mx = [float(r["max_fitness"]) for r in gl]; mn = [float(r["min_fitness"]) for r in gl]
fig, ax = plt.subplots(figsize=(3.2, 2.2))
ax.plot(gen, mx, color="#d95f02", lw=2, label="highest")
ax.plot(gen, avg, color="#1b6ca8", lw=2, label="average")
ax.plot(gen, mn, color="#7570b3", lw=1, ls=":", label="lowest")
ax.set_xlabel("generation"); ax.set_ylabel("validation macro-F1"); ax.legend(loc="lower right")
ax.set_title("GA fitness, seed 0")
fig.tight_layout(); fig.savefig(O + "ga_fitness.png"); plt.close(fig)

ga = json.load(open(R + "ga_final.json")); bo = json.load(open(R + "bo_final.json"))
fig, ax = plt.subplots(figsize=(3.2, 2.2))
ax.plot(range(1, len(ga["train_f1_curve"]) + 1), ga["train_f1_curve"], color="#1b6ca8", lw=2.4, label="GA choice")
ax.plot(range(1, len(bo["train_f1_curve"]) + 1), bo["train_f1_curve"], color="#d95f02", lw=1.2, ls="--", marker="o", ms=2.5, label="BO choice")
ax.set_xlabel("epoch"); ax.set_ylabel("training macro-F1")
ax.set_title("Retrain on train+val (B=18, relu)")
ax.text(0.97, 0.08, f"test F1 = {ga['test_f1']:.4f}\n(identical, same config)", transform=ax.transAxes, ha="right", fontsize=7.5)
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45))
fig.tight_layout(); fig.savefig(O + "final_train.png"); plt.close(fig)

# ---- NS1 GA population on landscape
snap = rows("ga_population_snapshots_seed0.csv")
fig, axs = plt.subplots(2, 2, figsize=(6.5, 3.0), sharex=True, sharey=True)
edges = [4.0] + [ (math.log2(BV[i]) + math.log2(BV[i+1]))/2 for i in range(len(BV)-1)] + [10.0]
panels = [0, 3, 7, 14]
dn = Normalize(vmin=0.955, vmax=0.968)
for ax, gn in zip(axs.ravel(), panels):
    pc = ax.pcolormesh(edges, [0, 1, 2, 3], M, cmap="viridis", vmin=0.88, vmax=0.966, shading="flat", alpha=0.55)
    pts = [r for r in snap if int(r["generation"]) == gn]
    xs = np.array([math.log2(int(r["B"])) for r in pts]); ys = np.array([ACTS.index(r["activation"]) + 0.5 for r in pts])
    rng = np.random.default_rng(gn); ys = ys + rng.uniform(-0.25, 0.25, len(ys))
    ages = np.array([int(r["age"]) for r in pts]); fit = np.array([float(r["fitness"]) for r in pts])
    sc = ax.scatter(xs, ys, s=18 + 34 * ages, c=fit, cmap="magma_r", norm=dn, edgecolors="black", linewidths=0.5, zorder=3)
    uniq = len({(r["B"], r["activation"]) for r in pts})
    ax.set_title(f"generation {gn}  ({uniq} distinct (B, act))", fontsize=8.5)
    ax.set_yticks([0.5, 1.5, 2.5]); ax.set_yticklabels(ACTS); ax.invert_yaxis(); ax.grid(False)
    ax.set_xlim(4, 10)
for ax in axs[1]: ax.set_xlabel("log2 B")
fig.tight_layout(rect=(0, 0, 0.88, 1))
cax = fig.add_axes([0.90, 0.17, 0.02, 0.68]); cb = fig.colorbar(sc, cax=cax); cb.set_label("individual fitness", fontsize=7.5); cb.ax.tick_params(labelsize=7)
fig.savefig(O + "ns1_ga_population.png"); plt.close(fig)

# ---- NS2 BO posterior
post = rows("bo_posterior_seed0.csv"); probes = rows("bo_probes_seed0.csv")
fig, axs = plt.subplots(3, 1, figsize=(6.5, 3.5), sharex=True)
for ax, a in zip(axs, ACTS):
    pr = [r for r in post if r["activation"] == a]
    x = np.array([float(r["log2B"]) for r in pr]); m = np.array([float(r["mean"]) for r in pr]); s = np.array([float(r["std"]) for r in pr])
    ax.fill_between(x, m - 2*s, m + 2*s, color="#9ecae1", alpha=0.5, label="GP mean ± 2 std")
    ax.plot(x, m, color="#08519c", lw=1.8, label="GP mean")
    gx = [math.log2(b) for b in BV]; gy = [grid[(a, b)] for b in BV]
    ax.plot(gx, gy, color="#e6550d", ls="--", lw=1.4, marker="s", ms=2.5, label="grid mean (truth)")
    pp = [r for r in probes if r["activation"] == a]
    sc = ax.scatter([math.log2(int(r["B"])) for r in pp], [float(r["fitness"]) for r in pp],
                    c=[int(r["iter"]) + 1 for r in pp], cmap="viridis", vmin=1, vmax=30, s=22, edgecolors="black", linewidths=0.4, zorder=4, label="probes")
    ax.set_ylim(0.84, 1.0); ax.set_yticks([0.85, 0.90, 0.95, 1.0]); ax.set_ylabel(f"{a}\nmacro-F1"); 
axs[0].legend(loc="upper right", ncol=2, fontsize=7)
axs[2].set_xlabel("log2 B")
fig.tight_layout(rect=(0, 0, 0.9, 1))
cax = fig.add_axes([0.92, 0.22, 0.02, 0.58]); cb = fig.colorbar(sc, cax=cax); cb.set_label("BO call number", fontsize=7.5); cb.ax.tick_params(labelsize=7)
fig.savefig(O + "ns2_bo_posterior.png"); plt.close(fig)

# ---- NS3 budget race
def curves(p, key_col, idx_col):
    by = collections.defaultdict(dict)
    for r in rows(p): by[r[key_col]][int(r[idx_col])] = float(r["best_so_far"])
    return by
def band(by, n):
    med, q1, q3, xs = [], [], [], []
    for i in range(n):
        v = [d[i] for d in by.values() if i in d]
        if len(v) < max(3, len(by) - 1): break
        xs.append(i + 1); med.append(np.median(v)); q1.append(np.quantile(v, .25)); q3.append(np.quantile(v, .75))
    return np.array(xs), np.array(med), np.array(q1), np.array(q3)
gaC = curves("ga_curve_repeats.csv", "seed", "unique_eval_index")
boC = curves("bo_curve_repeats.csv", "random_state", "unique_eval_index")
rsC = curves("random_curve_main.csv", "repeat", "eval_index")
fig, ax = plt.subplots(figsize=(6.5, 2.3))
for by, c, lab in [(gaC, "#1b6ca8", "GA"), (boC, "#d95f02", "BO"), (rsC, "#2ca02c", "random (39 grid cells)")]:
    x, m, a, b = band(by, 80)
    ax.step(x, m, where="post", color=c, lw=2, label=lab); ax.fill_between(x, a, b, step="post", color=c, alpha=0.15)
best0 = max(grid0.values()); bestm = max(grid.values())
ax.axhline(best0, color="k", ls=":", lw=1.2, label=f"best grid cell, seed 0 ({best0:.4f})")
ax.axhline(bestm, color="gray", ls="--", lw=1.2, label=f"best grid cell, 5-seed mean ({bestm:.4f})")
ax.axvline(30, color="gray", lw=0.6)
ax.set_xlim(0, 62); ax.set_ylim(0.935, 0.971)
ax.set_xlabel("unique evaluations"); ax.set_ylabel("best-so-far val macro-F1"); ax.legend(loc="lower right", fontsize=7)
fig.tight_layout(); fig.savefig(O + "ns3_budget_race.png"); plt.close(fig)
print("figs done")

# ---- T-S7 lr confound figure
import statistics as st
t7 = rows("ts7_lr_confound_runs.csv")
d = collections.defaultdict(list)
for r in t7: d[(r["activation"], float(r["lr"]), int(r["B"]))].append(float(r["fitness"]))
fig, axs = plt.subplots(1, 3, figsize=(6.5, 1.9), sharey=True)
Bs = [16, 64, 256, 1024]
cols = {0.3: "#1b6ca8", 1.0: "#d95f02", 3.0: "#2ca02c"}
for ax, a in zip(axs, ACTS):
    for lr in (0.3, 1.0, 3.0):
        ax.plot(range(4), [st.mean(d[(a, lr, b)]) for b in Bs], marker="o", ms=3.5, lw=1.6, color=cols[lr], label=f"lr {lr}")
    ax.set_xticks(range(4)); ax.set_xticklabels(Bs); ax.set_title(a); ax.set_xlabel("batch size B")
axs[0].set_ylabel("mean val macro-F1 (3 seeds)"); axs[0].legend(loc="lower left", fontsize=7)
for ax in axs: ax.set_ylim(0.86, 0.975)
axs[0].text(0.5, 0.5, "lr 3.0 is off scale\n(F1 0.09 to 0.32)", transform=axs[0].transAxes, ha="center", fontsize=7, color="#2ca02c")
fig.tight_layout(); fig.savefig(O + "ts7_lr.png"); plt.close(fig)
print("ts7 fig done")
