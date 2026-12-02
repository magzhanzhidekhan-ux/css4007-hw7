import csv, os
import gymnasium, numpy
from common import *

OUT = "outputs/fixed-policy"
os.makedirs(OUT, exist_ok=True)
with open("outputs/versions.txt", "w") as f:
    f.write(f"gymnasium {gymnasium.__version__}\nnumpy {numpy.__version__}\n")

for seed in (11, 22, 33):
    env = make_env()
    cutoffs = []
    with open(f"{OUT}/games_seed{seed}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","game","step","sum","dealer","ace","action","reward",
                    "next_sum","next_dealer","next_ace","terminal"])
        for g in range(1, 10001):
            # сырые next-наблюдения логируем как есть; END подставляет код обучения
            obs, _ = env.reset(seed=seed if g == 1 else None)
            obs = obs_t(obs)
            rows, done = [], False
            for step in range(1, MAX_ACTIONS + 1):
                a = baseline_action(obs)
                nobs, r, term, trunc, _ = env.step(a)
                nobs_t = obs_t(nobs)
                done = term or trunc
                rows.append([seed, g, step, *obs, a, float(r), *nobs_t, int(done)])
                if done: break
                obs = nobs_t
            if done: w.writerows(rows)
            else: cutoffs.append(g)
    with open(f"{OUT}/cutoffs_seed{seed}.txt", "w") as f:
        f.write(f"cutoff games: {cutoffs}\n")
    print(seed, "done, cutoffs:", len(cutoffs))