import csv
from collections import defaultdict
from common import *

OUT = "outputs/fixed-policy"
CPS = [100, 1000, 10000]
ALPHA, TOL, MAXS = 0.1, 1e-6, 10000

def load_games(seed):
    games = defaultdict(list)
    with open(f"{OUT}/games_seed{seed}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            s = (int(r["sum"]), int(r["dealer"]), int(r["ace"]))
            nxt = END if int(r["terminal"]) else (
                int(r["next_sum"]), int(r["next_dealer"]), int(r["next_ace"]))
            games[int(r["game"])].append((s, int(r["action"]), float(r["reward"]), nxt))
    return [games[g] for g in sorted(games)]

def model_eval(games):
    n_sa, n_sas, rs, states = defaultdict(int), defaultdict(int), defaultdict(float), set()
    for g in games:
        for s, a, r, nxt in g:
            states.add(s)
            if nxt != END: states.add(nxt)
            n_sa[(s, a)] += 1; n_sas[(s, a, nxt)] += 1; rs[(s, a, nxt)] += r
    trans = defaultdict(list)           # только пары (s, действие политики)
    for (s, a, nxt), c in n_sas.items():
        if a == baseline_action(s):
            trans[s].append((c / n_sa[(s, a)], rs[(s, a, nxt)] / c, nxt))
    observed = set(trans)               # состояния с наблюдённым действием политики
    V = {s: 0.0 for s in states}
    converged, sweeps = False, MAXS
    for k in range(1, MAXS + 1):        # синхронные свипы, без max
        new = {s: (sum(p * (r + (0.0 if n == END else V[n])) for p, r, n in trans[s])
                   if s in observed else 0.0) for s in states}
        delta = max(abs(new[s] - V[s]) for s in states)
        V = new
        if delta < TOL: converged, sweeps = True, k; break
    missing = {s for s in states if s not in observed}
    affected = {s for s in observed
                if any(n != END and n in missing for _, _, n in trans[s])}
    return V, missing, affected, converged, sweeps

def mc_eval(games):
    rets = defaultdict(list)
    for g in games:
        G = 0.0
        for s, a, r, nxt in reversed(g):
            G = r + G                   # gamma = 1
            rets[s].append(G)
    return {s: sum(v) / len(v) for s, v in rets.items()}, {s: len(v) for s, v in rets.items()}

def fmt(x): return "" if x is None else repr(x)

for seed in (11, 22, 33):
    games = load_games(seed)
    # TD(0): один последовательный проход, снимки на контрольных точках
    V_td, td_seen, snaps = defaultdict(float), set(), {}
    for i, g in enumerate(games, 1):
        for s, a, r, nxt in g:
            nv = 0.0 if nxt == END else V_td[nxt]
            V_td[s] += ALPHA * (r + nv - V_td[s]); td_seen.add(s)
        if i in CPS: snaps[i] = (dict(V_td), set(td_seen))

    final_counts = mc_eval(games)[1]
    union = sorted(final_counts)
    long_rows, final = [], None
    for N in CPS:
        sub = games[:N]
        Vm, miss, aff, conv, sw = model_eval(sub)
        mc_avg, mc_cnt = mc_eval(sub)
        Vt, seen = snaps[N]
        print(f"seed {seed} N={N}: model-based converged={conv} sweeps={sw}")
        for s in union:
            long_rows.append([seed, N, s[2], s[0], s[1], mc_cnt.get(s, 0),
                fmt(None if (s in miss or s not in Vm) else Vm[s]),
                fmt(mc_avg.get(s)), fmt(Vt[s] if s in seen else None),
                int(s in aff), int(conv), sw])
        if N == CPS[-1]: final = (Vm, miss, mc_avg, mc_cnt, Vt, seen)
    with open(f"{OUT}/values_seed{seed}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","games","ace","sum","dealer","visits","V_model","V_mc","V_td0",
                    "model_affected_by_missing_successor","model_converged","sweeps"])
        w.writerows(long_rows)

    # таблицы по сумме игрока и карте дилера, отдельно для ace=0/1 (после 10 000 игр)
    Vm, miss, mc_avg, mc_cnt, Vt, seen = final
    for ace in (0, 1):
        write_grid(f"{OUT}/grid_seed{seed}_ace{ace}_visits.csv",
                   lambda s, d: mc_cnt.get((s, d, ace), 0))
        write_grid(f"{OUT}/grid_seed{seed}_ace{ace}_model.csv",
                   lambda s, d: fmt(Vm[(s, d, ace)]) if (s, d, ace) in Vm and (s, d, ace) not in miss else "NA")
        write_grid(f"{OUT}/grid_seed{seed}_ace{ace}_mc.csv",
                   lambda s, d: fmt(mc_avg.get((s, d, ace))) or "NA")
        write_grid(f"{OUT}/grid_seed{seed}_ace{ace}_td0.csv",
                   lambda s, d: fmt(Vt[(s, d, ace)]) if (s, d, ace) in seen else "NA")

    # частые и редкие состояния на всех контрольных точках
    by_visits = sorted(union, key=lambda s: final_counts[s])
    keys = by_visits[:3] + by_visits[-3:]
    with open(f"{OUT}/key_states_seed{seed}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed","state(sum,dealer,ace)","games","visits","V_model","V_mc","V_td0"])
        for r in long_rows:
            if (r[3], r[4], r[2]) in keys:
                w.writerow([r[0], (r[3], r[4], r[2]), r[1], r[5], r[6], r[7], r[8]])