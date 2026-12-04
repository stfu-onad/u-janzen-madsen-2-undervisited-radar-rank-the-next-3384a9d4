"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON from /input/<id>.in and writes {"ranked": [...]}
to /output/<id>.out. Only games with visits < 25,000 are eligible.

Method (fitted on the 12 public practice snapshots, leave-one-case-out
avg score 0.555, 8/12 passing the 0.4 bar):
  * per game, robust features from its 14 daily counts: robust recent
    level (median of last 5 days, so a one-day spike cannot inflate it),
    log-linear growth slopes, monotonicity, favorites share, session
    length, age, and a geometric 30-day projection;
  * a logistic model turns the features into a breakout probability;
  * picks are games with probability >= 0.10, at most 8 (at most 4 in a
    slow week, where the platform median drift is below 0.98);
  * a no-breakout week is detected from the established games
    (visits >= 25,000): when their median week-over-week drift is below
    0.90 and total drift below 1.0 and no candidate looks strong, the
    answer is the empty list (an empty list scores 1 there, any pick 0).

Deterministic, standard library only, no network.
"""

import json
import math
import os
import statistics
import sys

# Logistic-regression weights fitted on the 12 public practice snapshots.
# Feature order: loglevel, s7, s14, ss, logtrend, grow, mono, fav10,
# sess10, loglevelreq, logvis, collapse, nzshare, logage, proj, burst.
W = [-0.02830172447431293, 0.01275807468507343, 0.32857962126058843,
     -0.1276867868295617, -0.21395368729544298, 0.19358730845017597,
     0.36835925180712753, 0.26098057413854614, 0.1653731037576453,
     0.1774181796159602, 0.009387074638854152, 0.21928295738826623,
     -0.10259824476342602, -0.26890906297275574, 0.25802227965301694,
     0.348976642001649]
MU = [4.320536070442283, 0.017356009268273912, 0.015532274080706843,
      0.05821458141250264, -0.024791537039427547, 0.06910601428350913,
      0.4918494623655913, 0.5246721000601701, 1.3898709677419345,
      -3.2841578518117642, 0.8059431624644287, 0.08625928564606886,
      0.8522580645161282, 0.8931936585068201, 9.305701861006254,
      4.653587893436873]
SD = [1.8411733888175672, 0.11975116027616406, 0.08595493761210897,
      0.16730392288166007, 0.6634882123142667, 0.6738115822137027,
      0.2322156987155992, 0.298469750266367, 0.7748135717201968,
      1.2115168678792254, 0.13163214184674826, 0.5909467125776093,
      0.2876971391497669, 0.39543577987570244, 1.7743379628260907,
      1.5579630132762776]
BIAS = -3.849262813922943

PICK_THRESHOLD = 0.10
MAX_PICKS = 8
QUIET_MAX_PICKS = 4
QUIET_DRIFT = 0.98
EMPTY_MED_DRIFT = 0.90
EMPTY_TOP_PROB = 0.45


def _median(values):
    return statistics.median(values) if values else 0.0


def _median_nonzero(values):
    nz = [v for v in values if v > 0]
    return statistics.median(nz) if nz else 0.0


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _slope_log(values):
    """Log-linear slope per day over the positive entries of values."""
    xs = []
    ys = []
    for i, v in enumerate(values):
        if v > 0:
            xs.append(float(i))
            ys.append(math.log(v))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def features(game):
    d = game.get("daily_visits") or []
    visits = game.get("visits") or 0
    nz = [v for v in d if v > 0]
    level = _median(d[-5:])
    level3 = _median(d[-3:])
    prev = _median_nonzero(d[-8:-3]) or level3 or 1.0
    trend = _clip(level3 / max(prev, 1.0), 0.05, 5.0)
    early = _median_nonzero(nz[:max(3, len(nz) // 2)]) if nz else 0.0
    grow = _clip(math.log(max(level, 1.0) / max(early, 1.0)), -1.0, 3.0)
    s7 = _slope_log(d[-7:])
    s14 = _slope_log(d)
    smooth = [sum(d[i:i + 3]) / 3.0 for i in range(max(0, len(d) - 2))]
    ss = _slope_log(smooth[-6:])
    last7 = [v for v in d[-7:] if v > 0]
    if len(last7) > 1:
        mono = sum(1 for a, b in zip(last7, last7[1:]) if b >= a) / (len(last7) - 1)
    else:
        mono = 0.0
    fav = (game.get("favorites") or 0) / visits if visits else 0.0
    sess = game.get("avg_session_min") or 0.0
    need = 100000 - visits
    req = need / 30.0
    prev_nz = _median_nonzero(d[-6:-1]) or level or 1.0
    collapse = _clip(math.log(max(d[-1], 1.0) / max(prev_nz, 1.0)), -2.0, 2.0)
    sl = _clip(s14, 0.0, 0.15)
    if sl > 0.005:
        fut = level * sum(math.exp(sl * t) for t in range(1, 31))
    else:
        fut = level * 30.0
    proj = math.log(max(visits + fut, 1.0))
    burst = math.log(max(d[-1], 1.0)) if len(nz) <= 4 else math.log(max(level, 1.0))
    return [
        math.log(max(level, 1.0)),
        _clip(s7, -0.2, 0.4),
        _clip(s14, -0.2, 0.4),
        _clip(ss, -0.2, 0.5),
        math.log(trend),
        grow,
        mono,
        fav * 10.0,
        sess / 10.0,
        math.log(max(level / max(req, 1.0), 0.01)),
        math.log(max(visits, 1.0)) / 10.0,
        collapse,
        len(nz) / 14.0,
        math.log(max(game.get("days_since_release") or 1, 1)) / 4.0,
        proj,
        burst,
    ]


def breakout_prob(game):
    feats = features(game)
    z = BIAS
    for f, w, mu, sd in zip(feats, W, MU, SD):
        z += w * (f - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def week_stats(games):
    """Median and total drift of established games (visits >= 25,000).

    Returns (median_drift, total_drift); (1.0, 1.0) when too few
    established games exist to judge the week.
    """
    est = [g for g in games if (g.get("visits") or 0) >= 25000]
    if len(est) < 10:
        return 1.0, 1.0
    ratios = []
    tot_a = 0.0
    tot_b = 0.0
    for g in est:
        d = g.get("daily_visits") or []
        if len(d) < 2:
            continue
        h = len(d) // 2
        a = sum(d[:h])
        b = sum(d[h:])
        tot_a += a
        tot_b += b
        if a > 0:
            ratios.append(b / a)
    if not ratios:
        return 1.0, 1.0
    med = statistics.median(ratios)
    tot = tot_b / tot_a if tot_a > 0 else 1.0
    return med, tot


def rank(snapshot):
    games = snapshot.get("games") or []
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= 25000:
            continue
        feats = features(g)
        # Projection is feature 14; use it as a deterministic tie-break
        # so equal probabilities always order the same way.
        scored.append((breakout_prob(g), feats[14], g["id"]))
    scored.sort(key=lambda t: (-t[0], -t[1]))
    if not scored:
        return []
    med_drift, total_drift = week_stats(games)
    top_prob = scored[0][0]
    if med_drift < EMPTY_MED_DRIFT and total_drift < 1.0 and top_prob < EMPTY_TOP_PROB:
        return []
    cap = QUIET_MAX_PICKS if med_drift < QUIET_DRIFT else MAX_PICKS
    return [gid for p, _proj, gid in scored if p >= PICK_THRESHOLD][:cap]


def find_paths():
    """Resolve (input_path, output_path) the way the grader mounts them."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        return sys.argv[1], None
    in_dir = "/input"
    out_dir = "/output"
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if names:
            name = names[0]
            return os.path.join(in_dir, name), os.path.join(out_dir, name[:-3] + ".out")
    return None, None


def main():
    in_path, out_path = find_paths()
    if in_path is None:
        data = json.load(sys.stdin)
        ranked = rank(data)
        sys.stdout.write(json.dumps({"ranked": ranked}) + "\n")
        return
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ranked = rank(data)
    text = json.dumps({"ranked": ranked}) + "\n"
    if out_path is None:
        sys.stdout.write(text)
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
