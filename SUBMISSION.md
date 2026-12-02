# HW7 submission — Blackjack

## AI-use declaration

I used Claude (Anthropic) through the claude.ai chat interface throughout this homework.

**Parts A and B (paper work):** Claude helped me understand the assignment and worked through the
state/action counting questions and the four paper calculations (model-based learning, direct
evaluation, TD(0), Q-learning) with me. I wrote all calculations out by hand, photographed them and
committed the photos before any learning code existed.

**Parts C and D (code):** Claude gave the project plan (fork, PyCharm, virtual environment, commit
order) and wrote the first versions of the scripts in `src/` (`learners.py`, `replay_paper.py`,
`common.py`, `collect_fixed.py`, `evaluate_fixed.py`, `run_qlearning.py`) and drafts of this file,
including draft explanations. I ran every script on my own machine, checked the results against my
paper calculations and edited the text. The first version of the replay script had a bug (it used
the action labels `hit`/`stick` while the CSV uses the codes `0`/`1`), which produced wrong
model-based and Q-learning values. I found it by comparing the output with my hand calculations,
it was fixed and the replay was rerun. All numbers in this file come from my own runs.

## Setup and reproduction

- OS / shell: Windows, PowerShell. Python 3.12.1 in a virtual environment `.venv`.
- Gymnasium version used: **1.4.0**. All versions are in `requirements.txt` and `outputs/versions.txt`:

```
cloudpickle==3.1.3
contourpy==1.4.0
cycler==0.12.1
Farama-Notifications==0.0.6
fonttools==4.69.1
gymnasium==1.4.0
kiwisolver==1.5.1
matplotlib==3.11.2
numpy==2.5.5
packaging==26.4
pillow==13.0.0
pyparsing==3.3.3
python-dateutil==4.0.0
typing_extensions==4.16.0
tzdata==2026.6
```

Commands:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Part C: fixed-history replay (outputs in outputs/paper-replay/)
python src/replay_paper.py

# Part D: fixed-policy evaluation
python src/collect_fixed.py      # 3 seeds x 10,000 games -> outputs/fixed-policy/games_seed*.csv
python src/evaluate_fixed.py     # model-based, Monte Carlo, TD(0) on the same saved games

# Part D: Q-learning, frozen-policy evaluation, plots
python src/run_qlearning.py      # outputs in outputs/qlearning/
```

Environment: `gym.make("Blackjack-v1", natural=False, sab=False)`, discount 1.0, learning rate 0.1,
tables initialised to zero. Actions: 0 = stick, 1 = hit.

## The game in my own words

- **State (what the learner sees):** the triple (player sum, dealer's showing card, usable ace yes/no).
  It is an observation, not the full game: the dealer's hidden card is not included.
- **Actions:** stick (0) ends my turn and the dealer plays; hit (1) draws one more card.
- **Rewards:** +1 for a win, −1 for a loss, 0 for a draw, given only when the game ends. A hit that
  does not bust gives 0. There is no natural-blackjack bonus in these settings.
- **Termination:** the game ends when I stick (after the dealer finishes) or when my sum exceeds 21
  (bust). After the end there is no further reward, so the continuation value is 0 (the marker END).
- **Why the usable-ace flag must be in the state:** the same sum means different things with and
  without it. A hard 17 busts on any ten, so hitting is dangerous. A soft 17 (an ace counted as 11)
  cannot bust on the next card, because the ace can drop to 1. The best action and the future
  returns differ, so without the flag two situations with different values would share one table
  entry. After a hit the flag can also change while the sum stays the same (state C to D: 17 with a
  usable ace, a ten is drawn, 17 without).

## Part A — Count states and actions

Paper answers and the comparison table are in the photos in the `paper/` folder. Key results:

| Game | Representation | Count formula | Type of count | Action representation | Legal actions in the example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (sum 12–21, dealer card 1–10, usable ace) | 10 × 10 × 2 = 200 observations; 200 × 2 = 400 Q entries | exact for this restricted table, not the whole state space | 2 labels (stick, hit) | 2 | dealer's hidden card |
| Durak | one hand of 6 cards from 36 | C(36,6) = 1,947,792 | part of the state | play a card, pick up, end attack | 4 (A♣, 7♥, Q♥, pick up) | opponent hand, order of stock |
| Durak | candidate opponent hands | C(29,6) = 475,020 | part of the hidden state | | | stock order not counted |
| Tic-tac-toe | board 3×3 | 3⁹ = 19,683 | upper bound (5,478 legally reachable positions) | 9 square labels | 5 (X to move) | none |
| Nim (2,3,4) | pile sizes, plus player to move | 3 × 4 × 5 = 60; × 2 = 120 | encoding count, upper bound | (pile, number removed) | 9 at (2,3,4); 3 at (0,1,2); 0 at terminal | none |

Notes: the Blackjack table leaves out sums below 12, the terminal marker and the hidden card. Durak
needs the largest Q-table because of the hidden information and the enormous number of hand,
table and stock combinations. The number of action labels is not the number of legal actions:
in tic-tac-toe there are 9 labels but only 5 empty squares in the example.

## Part B — Paper calculations

Original scans/photos, committed before any learning code: all images in the `paper/` folder.
Paper-work commit: **COMMIT_HASH** (https://github.com/magzhanzhidekhan-ux/css4007-hw7/commit/COMMIT_HASH).

Summary of my hand results (full working is in the photos), γ = 1, α = 0.1:

- Model-based: N(A,hit) = 3, N(B,stick) = 2, N(C,hit) = N(D,hit) = N(E,stick) = 1;
  T(A,hit,B) = 2/3, T(A,hit,END) = 1/3, mean reward R(B,stick,END) = (+1 − 1)/2 = 0;
  V1(A) = V2(A) = −1/3, V1 = V2 = 0 for B–E.
- Direct evaluation: A: returns 1, −1, −1 → −1/3 (n = 3); B: 1, −1 → 0 (n = 2); C, D, E: 0 (n = 1).
- TD(0): after pass 1 A = −0.08, B = −0.01; after pass 2 A = −0.14003, B = −0.0181; C, D, E = 0.
- Q-learning: after pass 1 Q(A,hit) = −0.08, Q(B,stick) = −0.01; after pass 2 Q(A,hit) = −0.13922,
  Q(B,stick) = −0.0181; the other entries are untried zeros.

Sample probabilities need not match the true game probabilities because they come from only four
games (three tries of hit at A gives 2/3 and 1/3, but the true chances depend on the card
distribution and the dealer's play).

## Part C — Reproduce the calculations

Full output: `outputs/paper-replay/replay_log.txt`; comparison file:
`outputs/paper-replay/paper_vs_program.csv`. The program result column is the output of
`python src/replay_paper.py`.

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-based | A | V1 and V2 | −0.3333 (−1/3) | −0.3333333333333333 | 0 | match |
| Model-based | B, C, D, E | V1 and V2 | 0 | 0 for each | 0 | match |
| Direct evaluation (MC) | A | average of returns 1, −1, −1 (n = 3) | −0.3333 | −0.3333333333333333 | 0 | match |
| Direct evaluation (MC) | B | average of returns 1, −1 (n = 2) | 0 | 0.0 | 0 | match |
| Direct evaluation (MC) | C, D, E | one visit each (n = 1) | 0 | 0.0 | 0 | match |
| TD(0) | A | after pass 1 | −0.08 | −0.08 | 0 | match |
| TD(0) | B | after pass 1 | −0.01 | −0.010000000000000009 | 9e-18 | floating-point rounding |
| TD(0) | A | after pass 2 | −0.14003 | −0.14003000000000002 | 2e-17 | floating-point rounding |
| TD(0) | B | after pass 2 | −0.0181 | −0.018100000000000005 | 5e-18 | floating-point rounding |
| TD(0) | C, D, E | after pass 2 | 0 | 0.0 | 0 | match |
| Q-learning | Q(A, hit) | after pass 1 | −0.08 | −0.08 | 0 | match |
| Q-learning | Q(B, stick) | after pass 1 | −0.01 | −0.010000000000000009 | 9e-18 | floating-point rounding |
| Q-learning | Q(A, hit) | after pass 2 | −0.13922 | −0.13922 | 0 | match |
| Q-learning | Q(B, stick) | after pass 2 | −0.0181 | −0.018100000000000005 | 5e-18 | floating-point rounding |
| Q-learning | Q(A, stick), Q(B, hit), Q(C/D/E, both) | after pass 2 | 0 (untried) | 0.0 (never tried) | 0 | initial values, not observed |

Greedy actions after two passes: A → stick (0 > −0.13922); B → hit (0 > −0.0181); C, D, E → tie.
The zeros for B-hit, A-stick and so on are initial values, not observed estimates, so they do not
show that those actions are good. (Q-learning maximises over both actions, including the untried
one: for example, pass 1, game 4, step 1 used maxNext = 0.1 = Q(B, stick), giving target 0.1 and
new Q(A, hit) = −0.08.)

**Discrepancy that was found and corrected.** The first version of the replay script compared and
stored actions as `hit`/`stick`, but the CSV stores the codes `0`/`1`. The model-based sweeps
printed all zeros (V1 = V2 = 0 for A, wrong; the correct value is −1/3), and Q-learning used a
different table key than the one it maximised over, giving Q(A, hit) = −0.15561 after pass 2 and a
wrong tie at A (correct: −0.13922). Comparing with my hand calculation exposed the problem; after
mapping codes and labels consistently the program matches the paper everywhere above.

**Why the four final tables need not agree.** Model-based evaluation solves for the policy value on
the empirical model (it uses all four games at once). Monte Carlo averages complete returns of
those games. TD(0) and Q-learning move each value only 10% toward the target per update and have
seen each transition twice, so they are still far from their long-run values (for A: −0.3333 for
model-based and Monte Carlo against −0.14003 for TD). Q-learning additionally maximises over
actions, so it estimates action values and not the value of the supplied policy. This replay checks
the update arithmetic; it does not test action selection or exploration.

## Part D — Simulated games

No game was cut off by the 100-action limit: 0 cut-offs in collection, training and evaluation
(`outputs/fixed-policy/cutoffs_seed*.txt`, `train_cutoffs` column in
`outputs/qlearning/eval_results.csv`). No games were excluded. Terminal transitions were converted
to END for the learners.

### Fixed-policy value estimates

- Shared logs (same games, same order, fed to all three methods):
  `outputs/fixed-policy/games_seed11.csv`, `games_seed22.csv`, `games_seed33.csv`.
- Checkpoint values after 100, 1,000 and 10,000 games with visit counts:
  `outputs/fixed-policy/values_seed*.csv`.
- State-value grids by player sum and dealer card, separately for `ace0` (no usable ace) and `ace1`
  (usable ace): `outputs/fixed-policy/grid_seed*_ace*_{visits,model,mc,td0}.csv`; `NA` means no estimate.
- Frequent versus rare states: `outputs/fixed-policy/key_states_seed*.csv`.
- Model-based evaluation (tolerance 0.000001, maximum 10,000 sweeps) converged in 5–12 sweeps in
  every checked run (12, 11, 6, 10, 11, 5, 11, 11 sweeps for the runs I looked at); the maximum was
  never reached, so no nonconvergence to report.

Treatment of missing information:

- A state with no observed action under the policy gets no model-based estimate (`NA`). It is not
  filled from game rules and not shown as an observed zero.
- A model-based value whose observed successor is missing is flagged in the column
  `model_affected_by_missing_successor`; a missing successor counts as 0 in that calculation, so
  such values are only approximate.
- Monte Carlo has an estimate only for states that were visited. TD(0) values for states never
  visited stay at their initial 0 and are marked `NA` in the grids.

**Comparison at frequent and rare states.** FILL_IN_FROM_KEY_STATES

### Q-learning and baseline evaluation

Training: 50,000 games per seed, α = 0.1, γ = 1.0, ε ∈ {0.2, 0}, exploration uniform over the two
actions, greedy ties broken randomly with a seeded generator. Evaluation: 10,000 new games with the
frozen greedy table, no updates, evaluation seeds 1011 / 1022 / 1033 paired with training seeds
11 / 22 / 33; the same evaluation seed was restarted for the baseline (hit below 20). Mean reward =
(wins − losses) / 10,000.

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | Q-learning, ε = 0.2 | 1011 | 4204 | 4894 | 902 | 0 | −0.0690 |
| 11 | Baseline (hit below 20) | 1011 | 2962 | 6462 | 576 | 0 | −0.3500 |
| 22 | Q-learning, ε = 0.2 | 1022 | 4209 | 4847 | 944 | 0 | −0.0638 |
| 22 | Baseline (hit below 20) | 1022 | 2935 | 6481 | 584 | 0 | −0.3546 |
| 33 | Q-learning, ε = 0.2 | 1033 | 4178 | 4941 | 881 | 0 | −0.0763 |
| 33 | Baseline (hit below 20) | 1033 | 2950 | 6496 | 554 | 0 | −0.3546 |
| 11 | Q-learning, ε = 0 | 1011 | 4102 | 4900 | 998 | 0 | −0.0798 |
| 11 | Baseline (hit below 20) | 1011 | 2962 | 6462 | 576 | 0 | −0.3500 |
| 22 | Q-learning, ε = 0 | 1022 | 4161 | 4909 | 930 | 0 | −0.0748 |
| 22 | Baseline (hit below 20) | 1022 | 2935 | 6481 | 584 | 0 | −0.3546 |
| 33 | Q-learning, ε = 0 | 1033 | 4227 | 4877 | 896 | 0 | −0.0650 |
| 33 | Baseline (hit below 20) | 1033 | 2950 | 6496 | 554 | 0 | −0.3546 |

The baseline is deterministic and uses the same evaluation seeds, so its rows for ε = 0 repeat those
for ε = 0.2. Training cut-offs were 0 for every run.

### Plots and learned policies

- Training curves (training mean reward in blocks of 1,000 games, solid; frozen-table evaluation,
  dashed; baseline evaluation, dotted): `outputs/qlearning/training_curves.png`, block values in
  `outputs/qlearning/train_blocks_*.csv`. Training rewards come from games played with exploration
  (ε = 0.2 for those runs) while learning, so they are not comparable one-to-one with the evaluation
  rewards, which use the frozen greedy table.
- Q-values and state-action visit counts: `outputs/qlearning/q_seed*_eps*.csv`.
- Hit/stick policy tables, separately without and with a usable ace:
  `outputs/qlearning/policy_seed*_eps*_ace0.csv` and `..._ace1.csv`.

### Explain your results

**Model, state values or action values; evaluation versus control.** Model-based learning estimates
transition probabilities and mean rewards from counts and then solves for the value of the supplied
policy on that learned model. Direct evaluation (every-visit Monte Carlo) learns state values by
averaging complete returns. TD(0) learns state values from single transitions by bootstrapping from
the current estimate of the next state. These three evaluate a given policy (hit below 20, stick at
20 or 21). Q-learning learns action values Q(s, a), needs no model and chooses actions itself: it
is control.

**Terminal transitions.** At a transition into END the continuation value is 0, so the target is
just the reward (for example −1 after a bust). Bootstrapping from a state after the end of the
game would add a value that does not exist.

**Usable ace.** With a usable ace the sum can drop by 10 without busting, so hitting is much safer.
The same sum therefore needs different actions with and without the flag, and the learned policy
tables are shown separately for `ace0` and `ace1`.

**Exploration and limited visits.** With ε = 0.2 about a fifth of the actions are random, so both
actions are tried in common states. With ε = 0 only the random tie-breaking and the zero
initialisation cause new actions to be tried. Rewards are mostly negative, so an untried action
(Q = 0) can look better than a tried one, which may be why ε = 0 still learned well here; this is a
hypothesis that I did not test. Rarely visited states have noisy Q-values, and states never visited
keep their initial zeros, which is an unreliable estimate and not an observed one. Ties, including
never-visited states, are broken randomly.

**Variation across seeds and effect of ε.** The mean reward of the learned policy lies between
−0.0638 and −0.0798 over the six runs. Within a seed, the difference between ε = 0.2 and ε = 0 is
about 0.011, and its sign changes between seeds (ε = 0.2 is better for seeds 11 and 22, ε = 0 is
better for seed 33). With 10,000 evaluation games the standard error of one mean reward is about
0.01, so these differences are not distinguishable from noise and I do not claim that either
setting is better.

**Did Q-learning improve on the baseline?** In all six runs the frozen Q-table beat the baseline,
by about 0.27 to 0.29 mean reward per game (for example −0.0690 against −0.3500 for seed 11,
ε = 0.2). This is far larger than the evaluation noise (about 0.01). There were no failures among
these six runs. The learned policy still has a negative mean reward, so the dealer keeps an edge.
Finite training does not guarantee improvement in general; these results are for three seeds and
this single setting only, and no exact value reference was supplied.