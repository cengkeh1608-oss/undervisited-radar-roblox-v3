#!/usr/bin/env python3
"""Undervisited Radar: rank eligible games by breakout probability.

Logistic model (37 features) fitted offline on the 12 public practice
snapshots; coefficients embedded below. List length chosen by seeded
Monte Carlo maximizing expected hidden-test points under the scoring
formula. A platform-drift gate returns an empty list on none-weeks.
Stdlib only, deterministic.
"""
import json
import math
import os
import random

MU = [8.06029, 4.71223, 4.62482, -3.33356, -3.42096, 0.099921, 0.0159856, 0.179148, 0.0164573, -2.36957, -2.25817, 0.0524672, 13.8987, 0.867821, 0.017862, 0.151562, 2.08548, 1.14961, 1.33167, 39.2353, 0.434624, 0.464593, 3.57277, 0.256344, 0.0954839, 0.551504, 0.0848992, -0.000471623, 0.00051569, 0.258065, 0.258065, 0.0146011, -0.00412544, -2.87108, 0.0666352, 1, 4.11072]
SD = [1.31499, 1.54611, 1.50224, 1.57896, 1.54053, 0.167301, 0.100175, 0.414739, 0.0966667, 1.41849, 1.59471, 0.029847, 7.74814, 0.8429, 0.123211, 0.502278, 2.70701, 0.490516, 1.16758, 196.147, 0.189707, 0.520005, 1.58174, 0.436614, 0.293882, 1.72814, 0.394279, 0.018863, 0.001922, 0.43757, 0.43757, 0.0558205, 0.0489206, 3.42588, 0.0947136, 1, 4.35028]
WLOG = [0.0105764, 0.229722, 0.208434, 0.203281, 0.181049, -0.189714, 0.0408116, -0.0280042, -0.00145759, 0.216976, 0.18309, 0.339682, 0.167147, -0.0510533, 0.0100777, 0.0519626, -0.183502, -0.0865561, 0.381756, -0.114186, 0.363797, -0.368346, -0.360898, -0.170776, 0.0593961, 0.185778, 0.116058, 0.224207, 0.135394, -0.305674, 0.0585991, 0.140956, -0.0779295, 0.201345, -0.0662408, 0, 0.0912482]
BLOG = -4.50245
GATE = -0.017
W = [1.0 / math.log2(i + 1) for i in range(1, 31)]


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def platform_drift(games):
    vals = []
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) < 14:
            continue
        if (g.get("visits") or 0) >= 25000 and (g.get("days_since_release") or 0) >= 14:
            a = sum(d[:7]) / 7.0
            b = sum(d[7:]) / 7.0
            vals.append((math.log(b + 1.0) - math.log(a + 1.0)) / 7.0)
    return median(vals)


def slope_log(d):
    n = len(d)
    if n < 2:
        return 0.0
    ys = [math.log(x + 1.0) for x in d]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den else 0.0


def features(g, drift):
    d = [float(x) for x in (g.get("daily_visits") or [])]
    while len(d) < 14:
        d = [0.0] + d
    d = d[-14:]
    v = float(g.get("visits") or 0)
    fav = float(g.get("favorites") or 0)
    sess = float(g.get("avg_session_min") or 0)
    age = int(g.get("days_since_release") or 1)
    nact = min(age, 14)
    act = d[14 - nact:]
    rate14 = sum(d) / 14.0
    rate7 = sum(d[7:]) / 7.0
    rate3 = sum(d[11:]) / 3.0
    rate_prev4 = sum(d[7:11]) / 4.0
    need = max((100000.0 - v) / 30.0, 1e-9)
    sl = slope_log(act)
    sl7 = slope_log(d[7:])

    def proj(decay):
        p = v
        r = max(rate3, 0.0)
        for t in range(1, 31):
            s_t = drift + (sl - drift) * (decay ** t)
            r = r * math.exp(max(min(s_t, 0.35), -0.35))
            p += r
        return p

    fs = fav / max(v, 1.0)
    staying = fs * sess
    mx = max(d) if d else 0.0
    var7 = sum((x - rate7) ** 2 for x in d[7:]) / 7.0
    cv7 = math.sqrt(var7) / (rate7 + 1.0)
    ups = sum(1 for i in range(8, 14) if d[i] > d[i - 1]) / 6.0
    young = 1.0 if age <= 3 else 0.0
    dnone = 1.0 if drift < -0.017 else 0.0
    dviral = 1.0 if drift > 0.02 else 0.0
    lr3 = math.log((rate3 + 1.0) / need)
    lr7 = math.log((rate7 + 1.0) / need)
    return [
        math.log(v + 1.0),
        math.log(rate3 + 1.0),
        math.log(rate7 + 1.0),
        lr3,
        lr7,
        rate3 / need,
        sl,
        sl7,
        sl - drift,
        math.log(proj(0.9) / 100000.0),
        math.log(proj(0.95) / 100000.0),
        fs,
        sess,
        staying,
        sl * staying,
        sl7 * staying,
        mx / (rate3 + 1.0),
        rate3 / (rate7 + 1.0),
        d[-1] / (rate7 + 1.0),
        (rate3 - rate_prev4) / (rate_prev4 + 1.0),
        ups,
        cv7,
        math.log(age),
        1.0 if age < 14 else 0.0,
        young,
        young * math.log(d[-1] + 1.0),
        young * staying,
        drift,
        drift * sl,
        dnone,
        dviral,
        sl * dviral,
        sl * dnone,
        lr3 * staying,
        rate14 / need,
        sum(1 for x in act if x > 0) / max(nact, 1),
        math.log(rate3 + 1.0) * staying,
    ]


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def prob(g, drift):
    x = features(g, drift)
    z = BLOG
    for j in range(len(WLOG)):
        z += WLOG[j] * (x[j] - MU[j]) / SD[j]
    return sigmoid(z)


def score_of(picks, T):
    if not T:
        return 1.0 if not picks else 0.0
    if not picks:
        return 0.0
    earned = sum(W[i] for i, p in enumerate(picks) if p in T)
    return earned / sum(W[:max(len(picks), min(len(T), 10))])


def points_of(s, has_breakouts):
    if not has_breakouts:
        return 5.0 if s == 1.0 else 0.0
    return 2.0 * (s >= 0.2) + 2.0 * (s >= 0.4) + 2.0 * (s >= 0.6)


def choose_list(cands, drift):
    if drift <= GATE or not cands:
        return []
    rng = random.Random(12345)
    top = cands[:60]
    ids = [c[0] for c in top]
    ps = [c[1] for c in top]
    sims_T = []
    for _ in range(1500):
        T = set()
        for gid, p in zip(ids, ps):
            if rng.random() < p:
                T.add(gid)
        sims_T.append(T)
    best_L, best_e = 0, -1.0
    for L in range(0, 11):
        picks = ids[:L]
        tot = 0.0
        for T in sims_T:
            tot += points_of(score_of(picks, T), bool(T))
        e = tot / len(sims_T)
        if e > best_e + 1e-12:
            best_e, best_L = e, L
    return ids[:best_L]


def solve(snap):
    games = snap.get("games") or []
    drift = platform_drift(games)
    cands = []
    seen = set()
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        v = g.get("visits")
        if not isinstance(gid, str) or gid in seen:
            continue
        if not isinstance(v, (int, float)) or isinstance(v, bool) or v >= 25000:
            continue
        seen.add(gid)
        try:
            p = prob(g, drift)
        except Exception:
            continue
        if p != p or p in (float("inf"), float("-inf")):
            continue
        cands.append((gid, p))
    cands.sort(key=lambda t: (-t[1], t[0]))
    return choose_list(cands, drift)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "rb") as f:
                snap = json.loads(f.read().decode("utf-8-sig"))
            if isinstance(snap, dict):
                ranked = solve(snap)
        except Exception:
            ranked = []
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as f:
            f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
