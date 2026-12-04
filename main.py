"""Undervisited Radar: rank games under 25k visits likely to pass 100k within 30 days.

Reads every <id>.in in $MAKEFUN_INPUT_DIR (default /input), writes <id>.out to
$MAKEFUN_OUTPUT_DIR (default /output). Weights come from weights.json (train.py).
"""
import json, math, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
LIMIT = 25000
GOAL = 100000
EMPTY_DRIFT = -0.115   # below this the week looks like "nothing breaks out"
QUIET_DRIFT = -0.012   # below this: quiet week
VIRAL_DRIFT = 0.09     # above this: viral week
LIST_LEN = {"quiet": 3, "normal": 5, "viral": 10}


def theil_sen(y):
    s = [(y[j] - y[i]) / (j - i) for i in range(len(y)) for j in range(i + 1, len(y))]
    return st.median(s) if s else 0.0


def drift(games):
    """Median log growth (last 7 days vs first 7) of established big games."""
    v = []
    for g in games:
        d = g["daily_visits"]
        if g["visits"] >= LIMIT and g["days_since_release"] > 60 and len(d) >= 14:
            v.append(math.log((sum(d[-7:]) + 1) / (sum(d[-14:-7]) + 1)))
    return st.median(v) if v else 0.0


def week_kind(dr):
    if dr < EMPTY_DRIFT:
        return "none"
    if dr < QUIET_DRIFT:
        return "quiet"
    if dr > VIRAL_DRIFT:
        return "viral"
    return "normal"


def features(g, dr):
    d = g["daily_visits"]
    n = len(d)
    age = g["days_since_release"]
    act = d[n - max(1, min(age, n)):]
    la = [math.log1p(x) for x in act]
    last = d[-3:]
    mx = max(act)
    peak_ago = (len(act) - 1 - act.index(mx)) / n
    visits = g["visits"]
    slope = theil_sen(la)
    k = len(la) - 1
    level = st.median([y + slope * (k - i) for i, y in enumerate(la)])
    gr = max(-0.2, min(0.15, slope))
    proj = math.log(sum(math.exp(level + gr * t * 0.97 ** t) for t in range(1, 31)))
    new = 1.0 if age <= 5 else 0.0
    fav = math.log1p(1000 * g["favorites"] / max(visits, 1))
    sess = math.log(g["avg_session_min"] + 1)
    need = math.log(GOAL - visits)
    return [
        math.log1p(visits),
        math.log1p(sum(last) / len(last)),
        slope,
        theil_sen(la[-7:]),
        math.log((mx + 1) / (st.median(act) + 1)),
        peak_ago,
        math.log(age),
        new,
        fav,
        sess,
        need,
        dr,
        dr * slope,
        proj - need,
        new * fav,
        new * sess,
        new * level,
    ]


def linear(w, x):
    return w[0] + sum(a * b for a, b in zip(w[1:], x))


def rank(snap, W):
    games = snap["games"]
    dr = drift(games)
    kind = week_kind(dr)
    elig = [g for g in games if g["visits"] < LIMIT]
    if kind == "none" or not elig:
        return [], kind
    mu, sd = W["mu"], W["sd"]
    rows = []
    for g in elig:
        x = [(a - m) / s for a, m, s in zip(features(g, dr), mu, sd)]
        logit = linear(W["logit"], x)
        margin = linear(W["reg"], x) - math.log(GOAL - g["visits"])
        rows.append((g["id"], logit, margin))
    r1 = {r[0]: i for i, r in enumerate(sorted(rows, key=lambda r: (-r[1], r[0])))}
    r2 = {r[0]: i for i, r in enumerate(sorted(rows, key=lambda r: (-r[2], r[0])))}
    order = sorted(r1, key=lambda k: (r1[k] + r2[k], r1[k], k))
    return order[: LIST_LEN[kind]], kind


def main():
    src = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    with open(os.path.join(HERE, "weights.json")) as f:
        W = json.load(f)
    os.makedirs(dst, exist_ok=True)
    for name in sorted(os.listdir(src)):
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(src, name), encoding="utf-8-sig") as f:
                picks, _ = rank(json.load(f), W)
        except Exception:
            picks = []
        with open(os.path.join(dst, name[:-3] + ".out"), "w") as f:
            json.dump({"ranked": picks}, f)


if __name__ == "__main__":
    main()
