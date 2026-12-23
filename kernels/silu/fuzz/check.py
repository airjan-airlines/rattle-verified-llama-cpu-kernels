"""check.py gen OUT STEP SEED | check.py check IN OUT: cases, and the specs' clauses tested on the kernel's outputs.

The screen is f64 numpy (its own error is about 2^-50, far below the unit measured, 2^-24). Every element that is worst in
its class, every special value and a random sample is then done again with mpmath at 400 bits, against the exact bound."""
import sys, struct
import numpy as np
import mpmath as mp
mp.mp.prec = 400
np.seterr(all="ignore")
SPECIAL = [0x00000000, 0x80000000, 1, 0x80000001, 2, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000, 0x7f7fffff, 0xff7fffff,
           0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000, 0x7f800001, 0x3f800000, 0xbf800000]
def bits(v): return struct.unpack("<I", struct.pack("<f", v))[0]
for v in (-88.0, -88.72284, -87.33655, -100.0, -103.0, -103.97, -104.0, -107.0, -108.5, -109.0, -110.0, -200.0, -709.0, -709.78,
          -710.0, -744.0, -745.2, -746.0, -1e4, 88.0, 88.73, 103.0, 709.8, 1e30, -1.2784645, 0.5, -0.5, 16.6, 17.4):
    b = bits(v); SPECIAL += [b - 1, b, b + 1]

def gen(path, step, seed):
    r = np.random.default_rng(seed)
    out = []
    def case(x, g):
        out.append(np.uint32([len(x)])); out.append(x.astype(np.uint32)); out.append(g.astype(np.uint32))
    def gates(n):
        # half are model-like (normal), half any bits
        model = r.normal(0, 3, n).astype(np.float32).view(np.uint32)
        return np.where(r.random(n) < 0.5, model, r.integers(0, 2**32, n, dtype=np.uint32))
    s = np.uint32(SPECIAL)
    x, g = np.meshgrid(s, s); case(x.ravel(), g.ravel())
    for n in range(71): case(r.normal(0, 8, n).astype(np.float32).view(np.uint32), gates(n))
    dense = np.arange(r.integers(0, step), 2**32, step, dtype=np.uint64).astype(np.uint32)
    near = np.concatenate([np.linspace(-112, 90, 400000), np.linspace(-105, -86, 300000), r.normal(0, 4, 300000)])
    every = np.concatenate([dense, near.astype(np.float32).view(np.uint32)])
    for i in range(0, len(every), 4096): case(every[i:i + 4096], gates(len(every[i:i + 4096])))
    np.concatenate(out).tofile(path)

def silu(x): return x / (1 + mp.exp(-x))
def check(inp, outp):
    a = np.fromfile(inp, np.uint32); o = np.fromfile(outp, np.uint32)
    xs, gs, ys, zs = [], [], [], []; at = got = cases = 0
    while at < len(a):
        n = int(a[at]); xs.append(a[at+1:at+1+n]); gs.append(a[at+1+n:at+1+2*n]); at += 1 + 2*n
        ys.append(o[got:got+n]); zs.append(o[got+n:got+2*n]); got += 2*n; cases += 1
    if got != len(o): sys.exit(f"FAIL: {len(o)} output words, expected {got}")
    xb = np.concatenate(xs); gb = np.concatenate(gs)
    x, g, y, z = (np.concatenate(v).view(np.float32) for v in (xs, gs, ys, zs))
    X, G, Y, Z = (v.astype(np.float64) for v in (x, g, y, z))
    fx, fg = np.isfinite(x), np.isfinite(g); bad = []
    def need(name, ok):
        if not ok.all():
            i = int(np.argmin(ok)); bad.append(name)
            print(f"FAIL {name}: {int((~ok).sum())} elements, first x={x[i]!r} (0x{xb[i]:08x}) g={g[i]!r} silu={y[i]!r} swiglu={z[i]!r}")
    # The specs' clauses that need no real numbers
    need("silu finite", ~fx | np.isfinite(y)); need("silu(+inf)", (x != np.inf) | (y == np.inf))
    need("silu NaN", ~(np.isnan(x) | (x == -np.inf)) | np.isnan(y))
    need("swiglu no NaN", ~(fx & fg) | ~np.isnan(z)); need("swiglu NaN", ~(np.isnan(x) | (x == -np.inf) | np.isnan(g)) | np.isnan(z))
    t = np.where(X < -700, X * np.exp(np.maximum(X, -5000)), X / (1 + np.exp(-X)))
    T = t * G
    e = np.abs(Y - t); E = np.abs(Z - T)
    b = np.abs(t) * (2.0**-24 + 2.0**-48) + 2.0**-150
    B = np.abs(T) * (2.0**-23 + 2.0**-46) + 2.0**-150 * (1 + 2.0**-22) * np.abs(G) + 2.0**-150
    slack = 1 + 2.0**-20
    need("silu bound", ~fx | (e <= b * slack)); fin = fx & fg & np.isfinite(z)
    need("swiglu bound", ~fin | (E <= B * slack)); need("swiglu overflow", ~(fx & fg & np.isinf(z)) | ((np.sign(T) == np.sign(z)) & (np.abs(T) >= 2.0**128 * (1 - 2.0**-22))))
    # Again with mpmath
    normal = fx & (np.abs(t) >= 2.0**-126)
    rel = np.where(normal, e / np.abs(t), 0); absn = np.where(fx & ~normal, e, 0)
    Fin = fin & (np.abs(T) >= 2.0**-126); Rel = np.where(Fin, E / np.where(Fin, np.abs(T), 1), 0)
    tight = np.where(fx, e / b, 0); Tight = np.where(fin, E / B, 0)
    some = np.random.default_rng(1).integers(0, len(x), 20000)
    top = [np.argsort(v)[-200:] for v in (rel, absn, tight, Rel, Tight)]
    worst = dict(silu=mp.mpf(0), swiglu=mp.mpf(0), rel=mp.mpf(0), abs=mp.mpf(0), Rel=mp.mpf(0)); fails = 0
    for i in np.unique(np.concatenate([some, np.arange(len(SPECIAL)**2)] + top)):
        if not fx[i]: continue
        r = silu(mp.mpf(float(x[i]))); d = abs(mp.mpf(float(y[i])) - r)
        q = d / (abs(r) * (mp.mpf(2)**-24 + mp.mpf(2)**-48) + mp.mpf(2)**-150 + mp.mpf(2)**-790)
        worst["silu"] = max(worst["silu"], q); fails += q > 1
        if abs(r) >= mp.mpf(2)**-126: worst["rel"] = max(worst["rel"], d / abs(r))
        else: worst["abs"] = max(worst["abs"], d)
        if fin[i]:
            h = mp.mpf(float(g[i])); d = abs(mp.mpf(float(z[i])) - r * h)
            q = d / (abs(r * h) * (mp.mpf(2)**-23 + mp.mpf(2)**-46) + (mp.mpf(2)**-150 + mp.mpf(2)**-172) * abs(h) + mp.mpf(2)**-150)
            worst["swiglu"] = max(worst["swiglu"], q); fails += q > 1
            if abs(r * h) >= mp.mpf(2)**-126 and abs(r) >= mp.mpf(2)**-126: worst["Rel"] = max(worst["Rel"], d / abs(r * h))
    if fails: bad.append("mpmath"); print(f"FAIL mpmath: {fails}")
    log = lambda v: f"2^{float(mp.log(v, 2)):.4f}" if v else "0"
    print(f"{cases} cases, {len(x)} elements, {int(fx.sum())} finite x, {int(np.isinf(z[fx & fg]).sum())} products overflowed")
    print(f"silu:   worst relative error {log(worst['rel'])} (normal results), worst absolute {log(worst['abs'])} (subnormal), {float(worst['silu']):.6f} of the bound")
    print(f"swiglu: worst relative error {log(worst['Rel'])} (normal), {float(worst['swiglu']):.6f} of the bound")
    print("FAILED: " + ", ".join(bad) if bad else "ALL CLAUSES HOLD"); sys.exit(bool(bad))
if sys.argv[1] == "gen": gen(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
else: check(sys.argv[2], sys.argv[3])
