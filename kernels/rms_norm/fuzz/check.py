"""check.py gen OUT ROWS SEED | check.py check IN OUT UPSTREAM: rows, and the specs' clauses tested on the outputs.

Each error is first taken in f64 (the exact sum of squares comes from math.fsum, since an f32's square is exact in f64).
The three worst elements of each row and function are then done again with mpmath at 400 bits on exact inputs, and it is
that error which is held to the exact bound. A screen error over 0.999 of the bound is always done again."""
import math, struct, sys
from collections import defaultdict
import numpy as np
import mpmath as mp
mp.mp.prec = 400
np.seterr(all="ignore")
EPS = [1e-5, 1e-6]
def gen(path, rows, seed):
    r = np.random.default_rng(seed); out = open(path, "wb")
    def case(x, eps, w=None):
        x = np.asarray(x, dtype=np.float32); n = len(x)
        if w is None: w = r.normal(0, 1, n) * (10.0 ** r.integers(-3, 4))
        out.write(struct.pack("<If", n, eps) + x.tobytes() + np.asarray(w, dtype=np.float32).tobytes())
    n_ = lambda: int(r.integers(1, 300)); e_ = lambda: float(r.choice(EPS)); sign = lambda n: r.choice([-1.0, 1.0], n)
    for n in range(1, 71): case(r.normal(0, 1, n), e_())
    for n in (1, 2, 7, 64, 2048): case(np.zeros(n), e_())                             # zero rows
    case(-np.zeros(5), 1e-5); case(np.zeros(5), 0.0)                                    # the second is in neither contract
    for _ in range(rows):
        n = n_(); case(r.normal(0, 10.0 ** r.uniform(-3, 3), n), e_())                # like a model's
        n = n_(); case(sign(n) * 2.0 ** r.uniform(-149, 63, n), e_())                 # mixed scales
        n = n_(); case(sign(n) * 2.0 ** r.uniform(-149, -40, n), e_())                # tiny beside eps
        n = n_(); case(sign(n) * 2.0 ** r.uniform(60, 63, n), e_())                   # the largest that RowF32 lets in
        n = n_(); case(sign(n) * 2.0 ** r.uniform(63.5, 127.9, n), e_())              # f32 squares overflow
        n = n_(); case(sign(n) * 2.0 ** r.uniform(-49, 20, n), 0.0)                   # eps = 0, in RowF32
        n = n_(); case(sign(n) * 2.0 ** r.uniform(-149, -60, n), 0.0)                 # eps = 0, f32 squares underflow
        n = n_(); case(np.full(n, r.uniform(0.5, 2)), e_())                           # all alike
        n = n_(); x = r.normal(0, 1e-3, n); x[-1] = 1000; case(x, e_())               # the last one dominates
        n = n_(); case(r.integers(0, 0x7f800000, n, dtype=np.uint32).view(np.float32), 2.0 ** r.uniform(-140, 127))
        n = n_(); case(r.normal(0, 1, n), e_(), sign(n) * 2.0 ** r.uniform(-149, 100, n))
        n = n_(); case(sign(n) * 2.0 ** r.uniform(-149, -120, n), e_(), sign(n) * 2.0 ** r.uniform(0, 100, n))
    for n in (2048, 4096, 65536, 2 ** 20):
        for _ in range(3): case(r.normal(0, 1, n), e_())
        case(sign(n) * 2.0 ** r.uniform(-60, 30, n), e_())
    out.close()

def f(v): return mp.mpf(float(v))
two = mp.mpf(2)
REL = {"rms_norm": lambda n: two**-24 + (n + 10) * two**-54,
       "f32": lambda n: mp.mpf(9) / 2**25 + two**-40 + n * two**-54}
REL["in_place"] = REL["f32"]; REL["mul"] = lambda n: REL["f32"](n) + two**-24 + two**-44
ABS = {"rms_norm": lambda w: two**-150 + two**-700, "f32": lambda w: two**-150, "in_place": lambda w: two**-150,
       "mul": lambda w: (two**-150 + two**-174) * abs(f(w)) + two**-150}
def check(a, b, u):
    data = open(a, "rb").read(); out = np.fromfile(b, np.float32); up = np.fromfile(u, np.float32)
    at = o = p = 0; fails = []; other = []; count = defaultdict(int); worst = {}; rows = defaultdict(int); found = defaultdict(int); differ = 0; most = {}
    while at < len(data):
        n, eps = struct.unpack_from("<If", data, at); x = np.frombuffer(data, np.float32, n, at + 8); w = np.frombuffer(data, np.float32, n, at + 8 + 4 * n)
        at += 8 + 8 * n; ys = {k: out[o + i * n:o + (i + 1) * n] for i, k in enumerate(REL)}; o += 4 * n
        ups = {"f32": up[p:p + n], "in_place": up[p:p + n], "mul": up[p + n:p + 2 * n]}; p += 2 * n
        for k, z in ups.items():
            same = (ys[k].view(np.uint32) == z.view(np.uint32)) | (np.isnan(ys[k]) & np.isnan(z))
            count["compared with upstream"] += n; differ += int((~same).sum())
            if not same.all(): other.append(f"differs from upstream: {k} n={n} eps={eps}")
        xd = x.astype(np.float64); total = math.fsum((xd * xd).tolist()); row = np.isfinite(x).all() and np.isfinite(eps) and eps >= 0
        radicand = sum((f(v) ** 2 for v in x), mp.mpf(0)) / n + f(eps) if n <= 300 else f(total) / n + f(eps)
        row = row and radicand > 0
        inner = row and (abs(x) <= 2.0 ** 63).all() and eps <= 2.0 ** 126 and radicand >= two ** -100
        rows["in Row"] += bool(row); rows["in RowF32"] += bool(inner); rows["in neither"] += not row
        if not row: continue
        c = 1 / mp.sqrt(radicand); weights = bool(np.isfinite(w).all() and (abs(w) <= 2.0 ** 100).all())
        if not inner:
            z = ups["f32"]; true = xd * float(c); found["rows in Row outside RowF32"] += 1
            if not np.isfinite(z).all(): found["... where upstream gives inf or NaN"] += 1
            elif (z == 0).all() and (abs(true) > 0.01).any(): found["... where upstream gives all zeros, and an answer is above 0.01"] += 1
            elif (abs(z - true) > 0.01 * abs(true) + 1e-40).any(): found["... where upstream is finite and off by over 1%"] += 1
        for k, y in ys.items():
            if (k != "rms_norm" and not inner) or (k == "mul" and not weights): continue
            wd = w.astype(np.float64) if k == "mul" else np.ones(n)
            exact = xd * float(c) * wd; rel, ab = float(REL[k](n)), np.array([float(ABS[k](v)) for v in w]) if k == "mul" and n <= 300 else (2.0**-150 * (abs(wd) * (1 + 2.0**-24) + 1) if k == "mul" else 2.0**-150)
            count[k] += n
            bad = ~np.isfinite(y)
            if bad.any(): fails.append(f"{k} n={n} eps={eps}: not finite at {int(np.argmax(bad))}"); continue
            part = abs(y.astype(np.float64) - exact) / (rel * abs(exact) + ab)
            for i in {*np.argsort(part)[-3:].tolist(), *np.nonzero(part > 0.999)[0][:200].tolist()}:
                t = f(x[i]) * c * (f(w[i]) if k == "mul" else 1); err = abs(f(y[i]) - t); bound = REL[k](n) * abs(t) + ABS[k](w[i])
                count["at 400 bits"] += 1
                if err > bound: fails.append(f"{k} n={n} eps={eps}: element {i}, x={x[i]!r}: {y[i]!r} for {mp.nstr(t, 10)}, error {mp.nstr(err / bound, 6)} of the bound"); break
                if err / bound > worst.get(k, (0,))[0]: worst[k] = (err / bound, n, float(x[i]))
                if abs(t) > two ** -120: most[k] = max(most.get(k, 0), err / abs(t) * two ** 24)
    assert o == len(out) and p == len(up), "lengths"
    print("rows:", dict(rows)); print("elements:", dict(count)); print("bitwise differences from upstream's C:", differ); print("finding:", dict(found))
    for k in worst: print(f"{k}: largest error {mp.nstr(worst[k][0], 8)} of the bound (n={worst[k][1]}, x={worst[k][2]:g}); largest relative error {mp.nstr(most.get(k, 0), 8)} x 2^-24")
    for l in fails[:12]: print("FAIL", l)
    for l in other[:4]: print("NOT UPSTREAM'S BITS:", l)
    print("ALL CLAUSES HOLD" if not fails else f"{len(fails)} FAILURES"); sys.exit(1 if fails else 2 if other else 0)
if sys.argv[1] == "gen": gen(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
else: check(*sys.argv[2:])
