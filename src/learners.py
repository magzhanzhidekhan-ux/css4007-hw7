from collections import defaultdict

ACTIONS = ["0", "1"]
END = "END"

def model_based(transitions):
    """Подсчёт N(s,a), N(s,a,s'), средних наград."""
    n_sa = defaultdict(int)
    n_sas = defaultdict(int)
    r_sum = defaultdict(float)
    for s, a, s2, r in transitions:
        n_sa[(s, a)] += 1
        n_sas[(s, a, s2)] += 1
        r_sum[(s, a, s2)] += r
    T = {k: n_sas[k] / n_sa[(k[0], k[1])] for k in n_sas}
    R = {k: r_sum[k] / n_sas[k] for k in n_sas}
    return n_sa, n_sas, T, R

def policy_evaluation_sweeps(states, policy, T, R, sweeps):
    """Синхронная оценка: V_{k+1}(s)=sum T*(R+V_k(s')). Без max."""
    V = {s: 0.0 for s in states}; V[END] = 0.0
    history = [dict(V)]
    for _ in range(sweeps):
        new = {END: 0.0}
        for s in states:
            a = policy[s]
            new[s] = sum(T[k] * (R[k] + V[k[2]])
                         for k in T if k[0] == s and k[1] == a)
        V = new
        history.append(dict(V))
    return history

def mc_every_visit(games, gamma=1.0):
    """games: список списков (s, a, s2, r). Возвращает returns, counts, averages."""
    returns = defaultdict(list)
    for g in games:
        G = 0.0
        for s, a, s2, r in reversed(g):
            G = r + gamma * G
            returns[s].append(G)
    counts = {s: len(v) for s, v in returns.items()}
    avgs = {s: sum(v) / len(v) for s, v in returns.items()}
    return dict(returns), counts, avgs

def td0_update(V, s, r, s2, alpha=0.1, gamma=1.0):
    old = V[s]
    nxt = 0.0 if s2 == END else V[s2]
    target = r + gamma * nxt
    V[s] = old + alpha * (target - old)
    return old, nxt, target, V[s]

def q_update(Q, s, a, r, s2, alpha=0.1, gamma=1.0):
    old = Q[(s, a)]
    nxt = 0.0 if s2 == END else max(Q[(s2, b)] for b in ACTIONS)
    target = r + gamma * nxt
    Q[(s, a)] = old + alpha * (target - old)
    return old, nxt, target, Q[(s, a)]