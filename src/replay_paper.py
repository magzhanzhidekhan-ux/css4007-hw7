import csv, os
from collections import defaultdict
from learners import *

OUT = "outputs/paper-replay"
os.makedirs(OUT, exist_ok=True)
STATES = ["A", "B", "C", "D", "E"]
POLICY = {"A": "1", "B": "0", "C": "1", "D": "1", "E": "0"}
ALPHA, GAMMA = 0.1, 1.0
log = open(f"{OUT}/replay_log.txt", "w", encoding="utf-8")

def p(*a):
    line = " ".join(str(x) for x in a)
    print(line); log.write(line + "\n")

def load_games(path="data/paper-games.csv"):
    games = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            games[int(row["game"])].append(
                (row["state"], row["action"], row["next_state"], float(row["reward"])))
    return [games[k] for k in sorted(games)]

games = load_games()
flat = [t for g in games for t in g]

# ---- Model-based ----
p("== MODEL-BASED ==")
n_sa, n_sas, T, R = model_based(flat)
for k in sorted(n_sa): p("N", k, n_sa[k])
for k in sorted(T):    p("T/R", k, "P=", repr(T[k]), "R=", repr(R[k]))
hist = policy_evaluation_sweeps(STATES, POLICY, T, R, 2)
for i, V in enumerate(hist): p(f"V{i}", {s: repr(V[s]) for s in STATES})

# ---- Monte Carlo ----
p("== DIRECT EVALUATION (every-visit MC) ==")
rets, cnt, avg = mc_every_visit(games, GAMMA)
for s in STATES: p(s, "returns", rets.get(s), "count", cnt.get(s, 0), "avg", repr(avg.get(s)))

# ---- TD(0): 2 прохода без сброса ----
p("== TD(0) ==")
V = {s: 0.0 for s in STATES}
for ps in (1, 2):
    for gi, g in enumerate(games, 1):
        for si, (s, a, s2, r) in enumerate(g, 1):
            old, nxt, tgt, new = td0_update(V, s, r, s2, ALPHA, GAMMA)
            p(f"pass{ps} game{gi} step{si} {s}->{s2} old={old!r} r={r} next={nxt!r} target={tgt!r} new={new!r}")
    p(f"after pass {ps}:", {s: repr(V[s]) for s in STATES})

# ---- Q-learning: 2 прохода ----
p("== Q-LEARNING ==")
Q = defaultdict(float)
for s in STATES:
    for a in ACTIONS: Q[(s, a)] = 0.0
for ps in (1, 2):
    for gi, g in enumerate(games, 1):
        for si, (s, a, s2, r) in enumerate(g, 1):
            old, nxt, tgt, new = q_update(Q, s, a, r, s2, ALPHA, GAMMA)
            p(f"pass{ps} game{gi} step{si} Q({s},{a}) old={old!r} r={r} maxNext={nxt!r} target={tgt!r} new={new!r}")
    p(f"after pass {ps}:", {k: repr(v) for k, v in sorted(Q.items())})
for s in STATES:
    qs = {a: Q[(s, a)] for a in ACTIONS}
    best = max(qs.values())
    p(s, qs, "greedy:", [a for a in ACTIONS if qs[a] == best])

# ---- Таблица сравнения с бумагой ----
with open(f"{OUT}/paper_vs_program.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["method", "state/state-action", "sweep/pass/update", "paper", "program", "difference"])
    for s in STATES:
        w.writerow(["TD(0)", s, "pass 2", "", repr(V[s]), ""])
        w.writerow(["MC", s, "avg", "", repr(avg.get(s)), ""])
        w.writerow(["ModelBased", s, "V2", "", repr(hist[2][s]), ""])
log.close()