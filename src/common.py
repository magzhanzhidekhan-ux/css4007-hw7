import csv
import gymnasium as gym

END = "END"
STICK, HIT = 0, 1
MAX_ACTIONS = 100

def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)

def obs_t(o):
    return (int(o[0]), int(o[1]), int(o[2]))

def baseline_action(obs):          # hit below 20, stick at 20/21
    return HIT if obs[0] < 20 else STICK

def play_game(env, choose, update=None, seed=None):
    """Одна игра. seed=None продолжает случайную последовательность среды.
    Возвращает (steps, cutoff). steps: (obs, action, reward, next_obs_or_END)."""
    obs, _ = env.reset(seed=seed)
    obs = obs_t(obs)
    steps = []
    for _ in range(MAX_ACTIONS):
        a = choose(obs)
        nobs, r, term, trunc, _ = env.step(a)
        nxt = END if (term or trunc) else obs_t(nobs)
        steps.append((obs, a, float(r), nxt))
        if update:
            update(obs, a, float(r), nxt)
        if term or trunc:
            return steps, False
        obs = nxt
    return steps, True

def write_grid(path, getter):
    """Таблица: строки = сумма игрока 4..21, столбцы = карта дилера 1..10."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["player_sum"] + list(range(1, 11)))
        for s in range(4, 22):
            w.writerow([s] + [getter(s, d) for d in range(1, 11)])