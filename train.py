"""Fit weights.json on the kit's 12 practice snapshots (stdlib only).

python train.py <kit>/examples           -> writes weights.json
python train.py <kit>/examples --loso    -> leave-one-snapshot-out report
"""
import json, math, os, sys
import main as M

L2 = 1.0  # ridge penalty for both models


def load(ex):
    snaps = []
    for i in range(1, 13):
        p = "p%02d" % i
        with open(os.path.join(ex, "input", p + ".in")) as f:
            snap = json.load(f)
        with open(os.path.join(ex, "reference", p + ".out")) as f:
            ref = json.load(f)
        dr = M.drift(snap["games"])
        rows = []
        for g in snap["games"]:
            if g["visits"] < M.LIMIT:
                out = ref["outcomes"][g["id"]]
                rows.append((M.features(g, dr), out >= M.GOAL, math.log1p(max(out - g["visits"], 0))))
        snaps.append((p, snap, set(ref["breakouts"]), rows))
    return snaps


def solve(A, b):
    n = len(b)
    A = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(A[r][c]))
        A[c], A[p] = A[p], A[c]
        for r in range(n):
            if r != c and A[r][c]:
                f = A[r][c] / A[c][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [A[i][n] / A[i][i] for i in range(n)]


def wls(X, y, w):
    """Weighted ridge least squares; X rows carry a leading 1 (not penalised)."""
    k = len(X[0])
    A = [[0.0] * k for _ in range(k)]
    b = [0.0] * k
    for x, t, s in zip(X, y, w):
        for i in range(k):
            xi = x[i] * s
            b[i] += xi * t
            Ai = A[i]
            for j in range(k):
                Ai[j] += xi * x[j]
    for i in range(1, k):
        A[i][i] += L2
    return solve(A, b)


def fit(rows):
    F = [r[0] for r in rows]
    k = len(F[0])
    mu = [sum(f[i] for f in F) / len(F) for i in range(k)]
    sd = [max(1e-9, math.sqrt(sum((f[i] - mu[i]) ** 2 for f in F) / len(F))) for i in range(k)]
    X = [[1.0] + [(a - m) / s for a, m, s in zip(f, mu, sd)] for f in F]
    yb = [1.0 if r[1] else 0.0 for r in rows]
    reg = wls(X, [r[2] for r in rows], [1.0] * len(X))
    w = [0.0] * (k + 1)
    for _ in range(25):  # Newton / IRLS
        z, s = [], []
        for x, t in zip(X, yb):
            e = sum(a * b for a, b in zip(w, x))
            p = 1 / (1 + math.exp(-max(-30, min(30, e))))
            v = max(p * (1 - p), 1e-6)
            z.append(e + (t - p) / v)
            s.append(v)
        w = wls(X, z, s)
    r = lambda v: [round(a, 5) for a in v]
    return {"mu": r(mu), "sd": r(sd), "logit": r(w), "reg": r(reg)}


def score(picks, T):
    if not picks:
        return 1.0 if not T else 0.0
    gain = sum(1 / math.log2(i + 2) for i, g in enumerate(picks) if g in T)
    n = max(len(picks), min(len(T), 10))
    return gain / sum(1 / math.log2(i + 2) for i in range(n))


def main():
    ex = sys.argv[1]
    snaps = load(ex)
    if "--loso" in sys.argv:
        tot = 0
        for p, snap, T, _ in snaps:
            W = fit([r for q, _, _, rows in snaps if q != p for r in rows])
            picks, kind = M.rank(snap, W)
            s = score(picks, T)
            tot += s
            hit = "".join("x" if g in T else "." for g in picks)
            print("%s |T|=%2d %-6s score %.3f %s %s" % (p, len(T), kind, s, "pass" if s >= 0.4 - 1e-9 else "FAIL", hit))
        print("mean %.3f" % (tot / len(snaps)))
        return
    W = fit([r for *_, rows in snaps for r in rows])
    with open(os.path.join(M.HERE, "weights.json"), "w") as f:
        json.dump(W, f, separators=(",", ":"))
    print("wrote weights.json")


if __name__ == "__main__":
    main()
