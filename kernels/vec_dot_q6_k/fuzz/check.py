"""check.py CASES EXPECTED ACTUAL: the integer sums must equal the oracle's, and each result must be within the
proved bound of the exact dot product, which is worked out here in whole numbers from the block's format and not
from the spec's text. The oracle's own error is measured against the same exact value, and must meet a bound for
its own count of roundings (2 for a term, n for a sum, and 8 to join the partial sums), over its 8 sums' sizes."""
import struct, sys
from fractions import Fraction as F
cases, expected, actual = (open(p, "rb").read() for p in sys.argv[1:4])
def frac(w):  # a binary32 as an exact number, or None
    e = w >> 23 & 255
    if e == 255: return None
    m = w & 0x7fffff | (0x800000 if e else 0)
    v = F(m) * (F(2) ** (max(e, 1) - 150))
    return -v if w >> 31 else v
def numbers(ql, qh, scales):  # scale * (quant - 32), by upstream's four runs of 32 in each half of the block
    out = [0] * 256
    for part in range(2):
        for l in range(32):
            low = ql[64 * part + l], ql[64 * part + 32 + l]; high = qh[32 * part + l]
            for run in range(4):
                q = (low[run % 2] >> 4 if run >= 2 else low[run % 2] & 15) | (high >> 2 * run & 3) << 4
                out[128 * part + 32 * run + l] = scales[8 * part + 2 * run + l // 16] * (q - 32)
    return out
assert len(expected) == len(actual), (len(expected), len(actual))
at = out = rows = blocks = nonzero = same = past = 0; worst = worst_oracle = worst_gap = 0.0; bad = 0
gamma = lambda k: F(k, 2**24 - k)
while at < len(cases):
    nb, = struct.unpack_from("<I", cases, at); at += 4
    exact = F(0); size = F(0); parts = F(0)
    for b in range(nb):
        d = frac(struct.unpack_from("<I", cases, at)[0]); ql = cases[at+4:at+132]; qh = cases[at+132:at+196]
        scales = struct.unpack_from("<16b", cases, at+196); dy = frac(struct.unpack_from("<I", cases, at+212)[0])
        y = struct.unpack_from("<256b", cases, at+216); at += 472
        terms = [w * v for w, v in zip(numbers(ql, qh, scales), y)]; s = sum(terms)
        want, = struct.unpack_from("<i", expected, out); got, = struct.unpack_from("<i", actual, out); out += 4
        if not (want == got == s): bad += 1; print("integer sums differ", want, got, s) if bad < 9 else None
        exact += d * dy * s; size += abs(d * dy * s); blocks += 1
        parts += abs(d * dy) * sum(abs(sum(terms[l::8])) for l in range(8))
    r, = struct.unpack_from("<I", actual, out); o, = struct.unpack_from("<I", expected, out); out += 4; rows += 1
    same += r == o; r, o = frac(r), frac(o)
    if r is None: bad += 1; print("not finite"); continue
    bound = gamma(nb + 3) * size + F(nb, 2**121)
    theirs = gamma(nb + 10) * parts + F(9 * nb + 9, 2**121)
    e, eo, gap = abs(r - exact), abs(o - exact) if o is not None else None, abs(r - o) if o is not None else None
    if e > bound: bad += 1; print("OUTSIDE OUR BOUND", nb, float(e), float(bound)) if bad < 9 else None
    if eo is None or eo > theirs: bad += 1; print("oracle outside its bound", nb)
    elif gap > bound + theirs: bad += 1; print("results too far apart") if bad < 9 else None
    past += eo is not None and eo > bound
    if size: nonzero += 1; worst = max(worst, float(e / bound)); worst_oracle = max(worst_oracle, float(eo / theirs)); worst_gap = max(worst_gap, float(gap / size))
print(f"{rows} rows ({nonzero} not zero), {blocks} blocks: {bad} failures; worst error / our bound {worst:.3f}; "
      f"oracle's / its bound {worst_oracle:.3f}; largest |ours - oracle| / size {worst_gap:.3g}; {same} rows equal the oracle's in each bit; the oracle is outside OUR bound in {past}")
sys.exit(bad != 0)
