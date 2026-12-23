"""check.py gen OUT CASES SEED | check.py check IN OUT LIB: cases, and the specs' clauses tested on the kernels' outputs.

The exact cosine and sine of position * frequency come from mpmath at 400 bits. Every element is screened in f64 with
those (its own error is about 2^-51, and the unit measured is 2^-24), and the worst of each class is done again with mpmath.
LIB is upstream.c, built natively. Two NaNs count as equal."""
import sys, ctypes
import numpy as np, warnings; warnings.filterwarnings("ignore")
import mpmath as mp
mp.mp.prec = 400
np.seterr(all="ignore")
SPECIAL = np.uint32([0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x00800000, 0x80800000, 0x7f7fffff, 0xff7fffff, 0x7f800000,
    0xff800000, 0x7fc00000, 0x7f800001, 0x3f800000, 0xbf800000, 0x3f7fffff, 0x3f800001, 0x7e800000, 0xfe800000, 0x34000000])
# Llama 3.1's factors (llama-model conversion: factor 8, low 1, high 4, original context 8192)
def llama3(f):
    wave = 2 * np.pi / f; low, high = 8192 / 1.0, 8192 / 4.0
    s = (8192 / wave - 1.0) / (4.0 - 1.0)
    return np.where(wave < high, 1.0, np.where(wave > low, 8.0, 1 / ((1 - s) / 8.0 + s)))

def gen(path, cases, seed):
    r = np.random.default_rng(seed); out = []
    def bits(n):
        b = r.integers(0, 2**32, n, dtype=np.uint32); s = r.random(n) < 0.3
        return np.where(s, r.choice(SPECIAL, n), b)
    def case(p, f, x, t):
        n = len(x); assert n == 2 * len(f) == len(t)
        out.append(np.uint32([n, p & 0xffffffff]).tobytes() + np.float64(f).tobytes() + np.uint32(x).tobytes() + np.uint32(t).tobytes())
    for c in range(cases):
        kind = c % 8
        n = int(r.choice([64, 128])) if kind < 6 else 2 * int(r.integers(0, 40))
        k = np.arange(n // 2); base = float(r.choice([10000.0, 500000.0]))
        f = base ** (-2.0 * k / max(n, 1))
        if kind in (1, 3): f = f / llama3(f)
        p = int(r.integers(0, 131073)) if kind < 6 else int(r.choice([0, 1, -1, 131072, 2**31 - 1, -2**31, int(r.integers(-2**31, 2**31))]))
        if kind == 6: f = r.choice([0.0, -0.0, 5e-324, -5e-324, 1.0, -1.0, 1e-300, 1e30, 2.0**899, -2.0**900, 0.5, np.pi / 4], n // 2)
        if kind == 7: f = r.normal(0, 1, n // 2) * 10.0 ** r.integers(-20, 20, n // 2)
        x = (r.normal(0, 1, n) * 10.0 ** r.integers(-3, 3)).astype(np.float32).view(np.uint32)
        if kind == 5: x = (r.uniform(-1, 1, n) * 2.0**126).astype(np.float32).view(np.uint32)
        if kind == 7: x = bits(n)
        t = bits(n)
        if kind < 4:
            a = r.uniform(0, 7, n // 2); t = np.stack([np.cos(a), np.sin(a)], 1).astype(np.float32).ravel().view(np.uint32)
        case(p, f, x, t)
    open(path, "wb").write(b"".join(out))

def check(inp, outp, lib):
    a = open(inp, "rb").read(); o = np.fromfile(outp, np.uint32)
    up = ctypes.CDLL(lib); ptr = lambda v: v.ctypes.data_as(ctypes.c_void_p)
    at = got = cases = pairs = 0; bad = []
    keep = []
    while at < len(a):
        n, p = np.frombuffer(a, np.uint32, 2, at); n = int(n); p = int(np.int32(p))
        f = np.frombuffer(a, np.float64, n // 2, at + 8); x = np.frombuffer(a, np.float32, n, at + 8 + 4 * n).copy()
        t = np.frombuffer(a, np.float32, n, at + 8 + 8 * n).copy(); at += 8 + 12 * n
        table, y, z, zi, yi = (o[got + i * n: got + (i + 1) * n] for i in range(5)); got += 5 * n; cases += 1; pairs += n // 2
        # Bits: the rotation is upstream's, by any table, and in place too
        def same(u, v):
            u = u.view(np.float32); v = v.view(np.float32)
            return bool(((u.view(np.uint32) == v.view(np.uint32)) | (np.isnan(u) & np.isnan(v))).all())
        want = np.zeros(n, np.float32); up.up_rotate_pairs(ctypes.c_int64(n), ctypes.c_int64(1), ptr(t), ptr(x), ptr(want), 1)
        if not same(z, want): bad.append(f"case {cases}: rotate differs from upstream")
        if not same(zi, want): bad.append(f"case {cases}: rotate_in_place differs from upstream")
        tb = table.copy().view(np.float32)
        up.up_rotate_pairs(ctypes.c_int64(n), ctypes.c_int64(1), ptr(tb), ptr(x), ptr(want), 1)
        if not same(y, want): bad.append(f"case {cases}: rope differs from upstream's rotation by its table")
        if not same(yi, want): bad.append(f"case {cases}: rope_in_place differs")
        keep.append((np.full(n // 2, p, np.int64), f, x.reshape(-1, 2), table.view(np.float32).reshape(-1, 2), y.view(np.float32).reshape(-1, 2),
                     t.reshape(-1, 2), z.view(np.float32).reshape(-1, 2)))
    if got != len(o): sys.exit(f"FAIL: {len(o)} output words, expected {got}")
    P, F, X, T, Y, U, Z = (np.concatenate(v) for v in zip(*keep))
    exact = [mp.mpf(int(p)) * mp.mpf(float(f)) for p, f in zip(P, F)]
    CS = [mp.cos_sin(e) for e in exact]
    C = np.array([float(c) for c, s in CS]); S = np.array([float(s) for c, s in CS]); A = np.array([abs(float(e)) for e in exact])
    slack = 1 + 2.0**-20
    c, s = T[:, 0].astype(np.float64), T[:, 1].astype(np.float64)
    if not ((abs(c) <= 1) & (abs(s) <= 1)).all(): bad.append("a table value is above 1")
    et = lambda v: (2.0**-24 + 2.0**-50) * abs(v) + (2.0**-53 + 2.0**-76) * A + 2.0**-149
    rc, rs = abs(c - C) / (et(C) * slack), abs(s - S) / (et(S) * slack)
    if not ((rc <= 1) & (rs <= 1)).all(): bad.append("table bound")
    x0, x1, y0, y1 = (v.astype(np.float64) for v in (X[:, 0], X[:, 1], Y[:, 0], Y[:, 1]))
    room = np.isfinite(x0) & np.isfinite(x1) & (abs(x0) + abs(x1) <= 2.0**127)
    er = lambda a, b: (3 * 2.0**-24 + 2.0**-46) * (abs(a) + abs(b)) + ((2.0**-53 + 2.0**-74) * A + 2.0**-148) * (abs(x0) + abs(x1)) + 2.0**-148
    r0 = np.where(room, abs(y0 - (x0 * C - x1 * S)) / (er(x0 * C, x1 * S) * slack), 0)
    r1 = np.where(room, abs(y1 - (x0 * S + x1 * C)) / (er(x0 * S, x1 * C) * slack), 0)
    if not ((r0 <= 1) & (r1 <= 1)).all(): bad.append("rope bound")
    u0, u1, z0, z1 = (v.astype(np.float64) for v in (U[:, 0], U[:, 1], Z[:, 0], Z[:, 1]))
    unit = room & (abs(u0) <= 1) & (abs(u1) <= 1)
    e2 = lambda a, b: (2.0**-23 + 2.0**-48) * (abs(a) + abs(b)) + 2.0**-148
    q0 = np.where(unit, abs(z0 - (x0 * u0 - x1 * u1)) / (e2(x0 * u0, x1 * u1) * slack), 0)
    q1 = np.where(unit, abs(z1 - (x0 * u1 + x1 * u0)) / (e2(x0 * u1, x1 * u0) * slack), 0)
    if not ((q0 <= 1) & (q1 <= 1)).all(): bad.append("rotation bound")
    # Again with mpmath, against the exact bounds
    M = lambda v: mp.mpf(float(v)); two = mp.mpf(2); seen = dict(table=mp.mpf(0), rope=mp.mpf(0), rotate=mp.mpf(0))
    pick = lambda v: np.argsort(v)[-150:]
    for i in np.unique(np.concatenate([pick(v) for v in (rc, rs, r0, r1, q0, q1)] + [np.random.default_rng(1).integers(0, len(P), 3000)])):
        e = abs(exact[i]); (cc, ss) = CS[i]
        for got_, v in ((T[i, 0], cc), (T[i, 1], ss)):
            seen["table"] = max(seen["table"], abs(M(got_) - v) / ((two**-24 + two**-50) * abs(v) + (two**-53 + two**-76) * e + two**-149))
        if room[i]:
            a, b = M(X[i, 0]), M(X[i, 1])
            for got_, u, v in ((Y[i, 0], a * cc, -b * ss), (Y[i, 1], a * ss, b * cc)):
                bound = (3 * two**-24 + two**-46) * (abs(u) + abs(v)) + ((two**-53 + two**-74) * e + two**-148) * (abs(a) + abs(b)) + two**-148
                seen["rope"] = max(seen["rope"], abs(M(got_) - (u + v)) / bound)
        if unit[i]:
            a, b, g, h = M(X[i, 0]), M(X[i, 1]), M(U[i, 0]), M(U[i, 1])
            for got_, u, v in ((Z[i, 0], a * g, -b * h), (Z[i, 1], a * h, b * g)):
                seen["rotate"] = max(seen["rotate"], abs(M(got_) - (u + v)) / ((two**-23 + two**-48) * (abs(u) + abs(v)) + two**-148))
    for k, v in seen.items():
        if v > 1: bad.append("mpmath " + k)
    log = lambda v: f"2^{np.log2(v):.3f}" if v > 0 else "0"
    model = (P >= 0) & (P <= 131072) & (abs(F) <= 1) & (np.abs(X) < 2.0**20).all(1) & np.isfinite(X).all(1) & (np.abs(X) > 2.0**-60).all(1)
    m = lambda v: float(v[model].max())
    print(f"{cases} cases, {pairs} pairs, {int(model.sum())} of them with a position up to 131072, a frequency up to 1 and usual inputs")
    print(f"those, table:  worst error {log(max(m(abs(c - C)), m(abs(s - S))))} absolute")
    R = np.hypot(x0, x1)
    print(f"those, rope:   worst error {log(max(m(abs(y0 - (x0 * C - x1 * S)) / R), m(abs(y1 - (x0 * S + x1 * C)) / R)))} of the pair's length |x|")
    print("largest part of the proved bound that was reached: " + ", ".join(f"{k} {float(v):.4f}" for k, v in seen.items()))
    kinds = {}
    for b in reversed(bad): b = b.split(": ", 1); kinds.setdefault(b[-1], []).append(b[0])
    for k, v in kinds.items(): print("FAIL", k, f"in {len(v)} cases" if v != [k] else "")
    print(f"FAILED: {len(kinds)} kinds" if bad else "ALL CLAUSES HOLD"); sys.exit(bool(bad))

if sys.argv[1] == "gen": gen(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
else: check(sys.argv[2], sys.argv[3], sys.argv[4])
