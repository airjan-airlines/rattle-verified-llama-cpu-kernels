"""check.py gen OUT full|small SEED | check.py check IN OUT [OTHER]: rows, and the specs' clauses tested on the outputs.

Every entry of every row is checked, and the exact softmax is worked out with mpmath at 300 bits. No f64 screen."""
import sys, struct
import numpy as np
import mpmath as mp
mp.mp.prec = 300
np.seterr(all="ignore")
INF = np.float32(np.inf); NAN = np.float32(np.nan)

def gen(path, size, seed):
    r = np.random.default_rng(seed); out = []
    def case(x, mask=None, scale=1.0):
        x = np.asarray(x, np.float32); mask = np.zeros(len(x), np.float32) if mask is None else np.asarray(mask, np.float32)
        out.extend([np.uint32([len(x)]), np.float32([scale]).view(np.uint32), x.view(np.uint32), mask.view(np.uint32)])
    def causal(n, k): m = np.zeros(n, np.float32); m[k:] = -INF; return m
    def anybits(n):
        b = r.integers(0, 2**32, n, dtype=np.uint32).view(np.float32); return np.where(np.isfinite(b), b, np.float32(1.5))
    for n in range(41):
        case(r.normal(0, 3, n), causal(n, n // 2 + 1), 0.125)
        case(r.normal(0, 3, n), r.normal(0, 3, n), -0.7)
    case([1, -2.5, -INF, 0]); case([1, 0, -INF]); case([-INF, 1]); case([1, -INF]); case([0, 0]); case([3e38, -3e38]); case([1e-45, 0])
    long = [64, 257, 1000, 4096] + ([131072] if size == "full" else [])
    for n in long:
        few = n > 5000
        case(r.normal(0, 1, n), causal(n, n // 3), 1 / 64**0.5)                        # like attention scores
        case(r.uniform(-400, 400, n), np.where(r.random(n) < 0.5, 0, -INF), 1.0)         # spread over hundreds, half masked
        case(np.full(n, 0.3), None, 3.0)                                                  # all equal: the largest sum
        if few: continue
        case(r.uniform(-10, 10, n), r.normal(0, 1, n), 0.5)
        x = r.normal(0, 1, n); x[r.integers(n)] = 60; case(x, None, 0.5)                  # peaked
        x = np.full(n, -INF); x[r.integers(n)] = r.normal(); case(x, x, 1.0)              # one unmasked
        case(r.uniform(-104.5, 0, n), None, 1.05)                                         # results around f32's subnormals
        x = r.uniform(-110, -80, n); x[-1] = 0; case(x, x, 0.1)
        case(anybits(n), np.where(r.random(n) < 0.2, -INF, 0), 1.0)                       # any finite bits; overflow in no score
        case(anybits(n), anybits(n), 8.0)                                                 # overflow in some
        case(r.choice([1e8, 1e8 + 8, 1e8 - 8, 1e-30, -3.0], n), None, 1e-7)              # differences that f64 has to round
        x = r.normal(0, 1, n); y = x.copy(); x[-1] = np.nan; case(x, y); x[-1] = INF; case(x, y)
        x[0] = np.nan; case(x); x[0] = -INF; case(x); case(np.full(n, -INF), None, 1.0); case(np.full(n, INF))
        x = r.normal(0, 1, n); case(x, np.full(n, -INF)); m = np.zeros(n); m[n // 2] = np.nan; case(x, m)
        x[:] = -1000 - x; x[-1] = 0.0; case(x)                                            # the largest is last
        x[0], x[-1] = 0.0, -1000; case(x)                                                 # or first
    np.concatenate(out).tofile(path)

def relative(n): return mp.mpf(2)**-22 + mp.mpf(2)**-34 + n * mp.mpf(2)**-51
ABS = mp.mpf(2)**-148
fails = {}; S = dict(rows=0, entries=0, masked=0, none=0, below=0, exact_one=0)
W = dict(rel=(0, ""), share=(0, ""), sum=(0, ""), sumshare=(0, ""), top=(0, ""), small=(0, ""))
def fail(clause, why): fails.setdefault(clause, []).append(why)
def worst(k, v, where):
    if v > W[k][0]: W[k] = (v, where)

def row(x, y, what):
    n = len(x); S["rows"] += 1; S["entries"] += n
    if n == 0: return
    fin = np.isfinite(x); where = f"{what}, n = {n}"
    if np.isnan(x).any() or (x == INF).any() or not fin.any():
        S["none"] += 1
        if not np.isnan(y).all(): fail("GivesNans", f"{where}: {y[~np.isnan(y)][:3]}")
        return
    m = mp.mpf(float(x[fin].max())); known = {}
    def weight(v):
        if v not in known: known[v] = mp.mpf(0) if v == -np.inf else mp.exp(mp.mpf(v) - m)
        return known[v]
    xs = x.tolist(); ys = y.tolist(); w = [weight(v) for v in xs]; total = mp.fsum(w); R = relative(n)
    for i, (v, t, u) in enumerate(zip(xs, w, ys)):
        t = t / total
        if not np.isfinite(u): fail("finite", f"{where}, entry {i}: {u}"); continue
        if v == -np.inf:
            S["masked"] += 1
            if struct.pack("<f", u) != b"\0\0\0\0": fail("masked", f"{where}, entry {i}: {u}")
            continue
        if not 0 <= u <= 1: fail("range", f"{where}, entry {i}: {u}")
        off = abs(mp.mpf(u) - t); share = off / (R * t + ABS)
        if share > 1: fail("bound", f"{where}, entry {i}: x = {v}, y = {u}, exact {mp.nstr(t, 12)}")
        worst("share", share, where); worst("top", u, where)
        if u == 1: S["exact_one"] += 1
        if t >= mp.mpf(2)**-126: worst("rel", off / t, f"{where}, exact {mp.nstr(t, 6)}")
        else: S["below"] += 1; worst("small", off, where)
    if np.isfinite(y).all():
        off = abs(mp.fsum(ys) - 1); worst("sum", off, where); worst("sumshare", off / (R + n * ABS), where)
        if off > R + n * ABS: fail("SumsToOne", f"{where}: off by {mp.nstr(off, 6)}")

def rows(path, out):
    a = np.fromfile(path, np.uint32); o = np.fromfile(out, np.uint32); at = to = 0
    while at < len(a):
        n = int(a[at]); f = lambda b: b.view(np.float32)
        yield (n, f(a[at + 1:at + 2])[0], f(a[at + 2:at + 2 + n]), f(a[at + 2 + n:at + 2 + 2 * n]),
               f(o[to:to + n]), f(o[to + n:to + 2 * n]), f(o[to + 2 * n:to + 3 * n]))
        at += 2 + 2 * n; to += 3 * n
    assert to == len(o), "length of the output"

def check(path, out):
    for n, scale, x, mask, y, w, z in rows(path, out):
        s = (x * scale).astype(np.float32) + mask
        bad = ~((s.view(np.uint32) == w.view(np.uint32)) | (np.isnan(s) & np.isnan(w)))
        if bad.any(): fail("AreScores", f"n = {n}, entry {bad.argmax()}: {w[bad.argmax()]} for {s[bad.argmax()]}")
        row(x, y, "softmax"); row(w, z, "softmax_masked")
    print(f"{S['rows']} rows, {S['entries']} entries: {S['masked']} masked, {S['below']} exact values below 2^-126, "
          f"{S['none']} rows without a softmax, {S['exact_one']} results of 1")
    show = lambda k: f"{mp.nstr(mp.mpf(W[k][0]), 6)} ({W[k][1]})"
    print("largest relative error, normal exact value:", show("rel")); print("largest absolute error, exact value below 2^-126:", show("small"))
    print("largest part of the proved bound used:", show("share")); print("largest |sum - 1|:", show("sum"), "; part of its bound:", show("sumshare"))
    print("largest result:", W["top"][0], "; proved relative bound at 4096:", mp.nstr(relative(4096), 8), "and at 131072:", mp.nstr(relative(131072), 8))
    for c, l in fails.items(): print(f"FAIL {c}: {len(l)}, first {l[0]}")
    print("ALL CLAUSES HOLD" if not fails else "BROKEN"); sys.exit(bool(fails))

def compare(path, a, b):
    count = differ = ulp = 0
    for p, q in zip(rows(path, a), rows(path, b)):
        for k in (4, 6):
            u, v = p[k], q[k]; ok = np.isfinite(u) & np.isfinite(v); count += len(u)
            assert (np.isnan(u) == np.isnan(v)).all()
            d = np.abs(u[ok].view(np.int32).astype(np.int64) - v[ok].view(np.int32).astype(np.int64))
            differ += int((d > 0).sum()); ulp = max(ulp, int(d.max(initial=0)))
        assert ((p[5].view(np.uint32) == q[5].view(np.uint32)) | (np.isnan(p[5]) & np.isnan(q[5]))).all(), "scores"
    print(f"{count} results: {differ} differ in bits ({100 * differ / count:.2f}%), by up to {ulp} units in the last place; the same scores and the same NaNs")

{"gen": lambda p, z, s: gen(p, z, int(s)), "check": check, "compare": compare}[sys.argv[1]](*sys.argv[2:])
