# Undervisited Radar

Ranks the Roblox games under 25,000 visits most likely to pass 100,000
visits within 30 days, from one snapshot JSON.

## Run

The grader runs one case at a time: it reads `/input/<id>.in` and the
program writes `/output/<id>.out` (it also accepts explicit paths:
`python3 main.py <input> <output>`).

```sh
python3 main.py /input/p01.in /output/p01.out
```

## Method

Per game, robust features from its 14 daily visit counts (median recent
level so a one-day spike cannot inflate it, log-linear growth slopes,
monotonicity, favorites share, session length, age, and a geometric
30-day projection) feed a logistic model fitted on the 12 public
practice snapshots. Picks are games with probability >= 0.10, at most 8
(at most 4 in a slow week). A no-breakout week is detected from the
established games' drift and answered with an empty list.

Local dev scores (official checker): 9/13 pass — ex1 1.000, p02 0.442,
p03 0.442, p06 0.531, p07 0.498, p08 0.870, p10–p12 1.000 (empty lists);
p01 0.000, p04 0.376, p05 0.250, p09 0.322. Leave-one-case-out estimate:
8/12 practice pass, avg score 0.555.

Deterministic, standard library only, no network. Runs in ~0.06 s/case.
