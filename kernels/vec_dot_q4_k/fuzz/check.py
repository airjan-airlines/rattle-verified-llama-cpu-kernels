"""check.py CASES EXPECTED ACTUAL: the integer sums must equal the oracle's, and each result must be within the
proved bound of the exact dot product, which is worked out here in whole numbers from the block's format and not
from the spec's text. The oracle's own error is measured against the same exact value, and must meet the bound for
its own count of roundings (3 for a term, n for a sum, and 9 to join the 8 partial sums and the mins)."""
import struct, sys
from fractions import Fraction as F
cases, expected, actual = (open(p, "rb").read() for p in sys.argv[1:4])
def frac(w):  # a binary32 as an exact number, or None
    e = w >> 23 & 255
    if e == 255: return None
    m = w & 0x7fffff | (0x800000 if e else 0)
    v = F(m) * (F(2) ** (max(e, 1) - 150))
    return -v if w >> 31 else v
assert len(expected) == len(actual), (len(expected), len(actual))
at = out = rows = blocks = nonzero = 0; worst = worst_oracle = worst_gap = 0.0; at_worst = ''; bad = 0; tightest = 0.0
gamma = lambda k: F(k, 2**24 - k)
while at < len(cases):
    nb, = struct.unpack_from("<I", cases, at); at += 4
    exact = F(0); size = F(0); parts = F(0)
    for b in range(nb):
        d, dm = (frac(w) for w in struct.unpack_from("<II", cases, at)); s = cases[at+8:at+20]; q = cases[at+20:at+148]
        dy = frac(struct.unpack_from("<I", cases, at+148)[0]); y = struct.unpack_from("<256b", cases, at+152); at += 440
        bits = [[(s[j] & 63, s[j+4] & 63) for j in range(4)], [((s[j+8] & 15) + (s[j] >> 6 << 4), (s[j+8] >> 4) + (s[j+4] >> 6 << 4)) for j in range(4)]]
        pairs = bits[0] + bits[1]; quants = 0; mins = 0; absolute = [0] * 8
        for g in range(4):
            for l in range(32):
                for half in range(2):
                    i = 64*g + 32*half + l; sc, mn = pairs[2*g + half]
                    v = q[32*g + l] >> 4 if half else q[32*g + l] & 15
                    quants += sc * v * y[i]; mins += mn * y[i]; absolute[i % 8] += sc * v * y[i]
        want = struct.unpack_from("<ii", expected, out); got = struct.unpack_from("<ii", actual, out); out += 8
        if not (want == got == (quants, mins)): bad += 1; print("integer sums differ", want, got, (quants, mins)) if bad < 9 else None
        exact += dy * (d * quants - dm * mins); size += abs(d*dy*quants) + abs(dm*dy*mins); blocks += 1
        parts += abs(d*dy) * sum(map(abs, absolute)) + abs(dm*dy*mins)
    r, = struct.unpack_from("<I", actual, out); o, = struct.unpack_from("<I", expected, out); out += 4; rows += 1
    r, o = frac(r), frac(o)
    if r is None: bad += 1; print("not finite"); continue
    bound = gamma(nb + 4) * size + F(2*nb + 1, 2**124)
    theirs = gamma(nb + 12) * parts + F(9*nb + 9, 2**124)
    e, eo, gap = abs(r - exact), abs(o - exact) if o is not None else None, abs(r - o) if o is not None else None
    if e > bound: bad += 1; print("OUTSIDE OUR BOUND", nb, float(e), float(bound))
    if eo is None or eo > theirs: bad += 1; print("oracle outside its bound", nb)
    elif gap > bound + theirs: bad += 1; print("results too far apart")
    if size and gap is not None and float(gap / size) > worst_gap: at_worst = f"{nb} blocks, size {float(size):.3g}, partial sums' size {float(parts):.3g}, gap {float(gap):.3g}, tiny part {float(F(2*nb+1, 2**124)):.3g}, our error {float(e):.3g}, the oracle's {float(eo):.3g}"
    if size: nonzero += 1; worst = max(worst, float(e / bound)); worst_oracle = max(worst_oracle, float(eo / theirs)); worst_gap = max(worst_gap, float(gap / size))
print(f"{rows} rows ({nonzero} not zero), {blocks} blocks: {bad} failures; worst error / our bound {worst:.3f}; "
      f"oracle's / its bound {worst_oracle:.3f}; largest |ours - oracle| / size {worst_gap:.3g} ({at_worst})")
sys.exit(bad != 0)
