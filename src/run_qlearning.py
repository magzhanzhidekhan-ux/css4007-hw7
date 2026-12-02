import csv, os
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

OUT = "outputs/qlearning"
os.makedirs(OUT, exist_ok=True)
ALPHA, GAMMA = 0.1, 1.0
SEEDS = {11: 1011, 22: 1022, 33: 1033}
N_TRAIN, N_EVAL = 50000, 10000

def train(seed, eps):
    env, rng = make_env(), np.random.default_rng(seed)
    Q = defaultdict(lambda: [0.0, 0.0]); N = defaultdict(lambda: [0, 0])
    def choose(obs):
        if eps > 0 and rng.random() < eps:           # ветка исследования
            return int(rng.integers(2))
        q = Q[obs]
        if q[0] == q[1]: return int(rng.integers(2))  # случайный выбор при ничьей
        return int(q[1] > q[0])
    def update(obs, a, r, nxt):
        nv = 0.0 if nxt == END else max(Q[nxt])       # терминал: продолжение 0
        Q[obs][a] += ALPHA * (r + GAMMA * nv - Q[obs][a]); N[obs][a] += 1
    rewards, cutoffs = [], []
    for g in range(N_TRAIN):
        steps, cut = play_game(env, choose, update, seed if g == 0 else None)
        if cut: cutoffs.append(g + 1); continue       # не win/loss/draw
        rewards.append(steps[-1][2])
    return ({k: list(v) for k, v in Q.items()}, dict(N), rewards, cutoffs)

def evaluate(choose, seed):
    env = make_env(); w = l = d = cut = 0
    for g in range(N_EVAL):
        steps, c = play_game(env, choose, None, seed if g == 0 else None)
        if c: cut += 1; continue
        r = steps[-1][2]
        w += r > 0; l += r < 0; d += r == 0
    n = w + l + d
    return dict(wins=int(w), losses=int(l), draws=int(d), cutoffs=cut,
                mean_reward=(w - l) / n if n else float("nan"))

def greedy_label(q, n):
    if q is None or n[0] + n[1] == 0: return "unvisited"
    if q[0] == q[1]: return "tie"
    return "hit" if q[1] > q[0] else "stick"

results, curves = [], {}
for eps in (0.2, 0.0):
    for seed, eseed in SEEDS.items():
        Q, N, rewards, cutoffs = train(seed, eps)
        tag = f"seed{seed}_eps{eps}"
        with open(f"{OUT}/q_{tag}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ace","sum","dealer","Q_stick","Q_hit","N_stick","N_hit","greedy"])
            for obs in sorted(N):
                w.writerow([obs[2], obs[0], obs[1], *Q[obs], *N[obs], greedy_label(Q[obs], N[obs])])
        for ace in (0, 1):                             # таблицы hit/stick по usable ace
            write_grid(f"{OUT}/policy_{tag}_ace{ace}.csv",
                       lambda s, d: greedy_label(Q.get((s, d, ace)), N.get((s, d, ace), [0, 0])))
        blocks = [float(np.mean(rewards[i:i + 1000])) for i in range(0, len(rewards), 1000)]
        curves[(eps, seed)] = blocks
        with open(f"{OUT}/train_blocks_{tag}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["block_of_1000_games","mean_train_reward"])
            for i, b in enumerate(blocks, 1): w.writerow([i, b])
        # замороженная таблица: greedy, без обновлений; та же затравка среды для каждой политики
        erng = np.random.default_rng(eseed)
        def q_greedy(obs):
            q = Q.get(obs)
            if q is None or q[0] == q[1]: return int(erng.integers(2))
            return int(q[1] > q[0])
        for name, pol in (("q_greedy", q_greedy), ("baseline_hit_below_20", baseline_action)):
            res = evaluate(pol, eseed)
            results.append(dict(train_seed=seed, eval_seed=eseed, epsilon=eps, policy=name,
                                train_cutoffs=len(cutoffs), **res))
            print(tag, name, res, "train cutoffs:", len(cutoffs))

with open(f"{OUT}/eval_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
colors = {11: "tab:blue", 22: "tab:orange", 33: "tab:green"}
for ax, eps in zip(axes, (0.2, 0.0)):
    for seed in SEEDS:
        ax.plot(range(1, len(curves[(eps, seed)]) + 1), curves[(eps, seed)],
                color=colors[seed], label=f"training, seed {seed}")
        for r in results:
            if r["train_seed"] == seed and r["epsilon"] == eps:
                ax.axhline(r["mean_reward"], color=colors[seed],
                           ls="--" if r["policy"] == "q_greedy" else ":", alpha=0.7)
    ax.set_title(f"epsilon = {eps}  (solid: training; dashed: frozen Q eval; dotted: baseline eval)", fontsize=9)
    ax.set_xlabel("block of 1,000 training games"); ax.grid(alpha=0.3)
axes[0].set_ylabel("mean reward"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/training_curves.png", dpi=150)