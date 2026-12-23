"""check.py CASES WANT GOT: each result must be within the proved bound of the exact dot product of the weights that the
bytes stand for with the f32 activations. Both are worked out here in whole numbers, from the formats' layout and not
from the spec's text. Then ours and llama.cpp's results are compared: both use the same quants, so they may differ by
the rounding part of the bound, with a larger count of roundings for upstream (2n + 20) than for ours."""
import struct, sys
from fractions import Fraction as F
cases, want, got = (open(p, "rb").read() for p in sys.argv[1:4])
def f32(w):  # in units of 2^-149, or None
    e = w >> 23 & 255
    if e == 255: return None
    m = (w & 0x7fffff | (0x800000 if e else 0)) << max(e, 1) - 1
    return -m if w >> 31 else m
def f16(b, i):  # in units of 2^-24
    h = b[i] | b[i + 1] << 8; e = h >> 10 & 31; assert e != 31
    m = (h & 1023 | (1024 if e else 0)) << max(e, 1) - 1
    return -m if h >> 15 else m
def q4(b):  # the weights and their masses, in units of 2^-24
    d, dmin, p = f16(b, 0), f16(b, 2), b[4:16]
    scales = [p[j] & 63 for j in range(4)] + [p[8 + j] & 15 | p[j] >> 6 << 4 for j in range(4)]
    mins = [p[4 + j] & 63 for j in range(4)] + [p[8 + j] >> 4 | p[4 + j] >> 6 << 4 for j in range(4)]
    W, M = [0] * 256, [0] * 256
    for i in range(256):
        v = b[16 + 32 * (i // 64) + i % 32]; q = v >> 4 if i & 32 else v & 15; j = i // 32
        a, c = d * scales[j] * q, dmin * mins[j]; W[i] = a - c; M[i] = abs(a) + abs(c)
    return W, M
def q6(b):
    d, W = f16(b, 208), [0] * 256
    for i in range(256):
        g, r = divmod(i, 128); low = b[64 * g + r % 64]; low = low >> 4 if r >= 64 else low & 15
        s = b[192 + i // 16]; W[i] = d * (s - 256 if s > 127 else s) * ((low | (b[128 + 32 * g + r % 32] >> 2 * (r // 32) & 3) << 4) - 32)
    return W, [abs(w) for w in W]
gamma = lambda k: F(k, 2**24 - k)
unit = F(1, 2**173); slip_of = lambda peak: F(peak, 2**149) * F(1, 254) * F(8193, 8192) + F(127, 2**128)
if len(got) != len(want): sys.exit(f"the output has {len(got)} bytes, and should have {len(want)}")
at = out = bad = same = past = 0; rows = {4: 0, 6: 0}; blocks = 0; worst = {4: 0.0, 6: 0.0}; gap_worst = 0.0; nan = outside = far = 0
while at < len(cases):
    f, nb = struct.unpack_from("<II", cases, at); at += 8; size = 144 if f == 4 else 210; w = cases[at:at + size * nb]; at += size * nb
    x = [f32(v) for v in struct.unpack_from(f"<{256 * nb}I", cases, at)]; at += 1024 * nb
    exact = 0; quantization = F(0); mass = F(0)
    for b in range(nb):
        W, M = (q4 if f == 4 else q6)(w[size * b:size * (b + 1)]); X = x[256 * b:256 * (b + 1)]; slip = slip_of(max(map(abs, X)))
        exact += sum(u * v for u, v in zip(W, X)); quantization += F(sum(map(abs, W)), 2**24) * slip
        mass += sum(m * abs(v) for m, v in zip(M, X)) * unit + F(sum(M), 2**24) * slip
    exact *= unit; under = F(2 * nb + 1, 2**124) if f == 4 else F(nb, 2**121); k = 4 if f == 4 else 3
    rounding = gamma(nb + k) * mass + under; bound = quantization + rounding
    r, o = f32(struct.unpack_from("<I", got, out)[0]), f32(struct.unpack_from("<I", want, out)[0]); same += got[out:out + 4] == want[out:out + 4]; out += 4
    rows[f] += 1; blocks += nb
    if r is None: bad += 1; nan += 1; print(f"q{f}_K, {nb} blocks: not finite") if bad < 6 else None; continue
    if o is None: bad += 1; print("the oracle isn't finite"); continue
    r, o = F(r, 2**149), F(o, 2**149); e, eo, gap = abs(r - exact), abs(o - exact), abs(r - o)
    if e > bound: bad += 1; outside += 1; print(f"q{f}_K, {nb} blocks: OUTSIDE THE BOUND: {float(r):.9g}, exact {float(exact):.9g}, bound {float(bound):.3g}, upstream {float(o):.9g}") if outside < 6 else None
    elif gap > rounding + gamma(2 * nb + 20) * mass + 4 * under: bad += 1; far += 1; print(f"q{f}_K: TOO FAR FROM UPSTREAM: {float(r):.9g} {float(o):.9g}") if far < 6 else None
    past += eo > bound
    if bound > under: worst[f] = max(worst[f], float(e / bound)); gap_worst = max(gap_worst, float(gap / mass)) if mass else gap_worst
print(f"{rows[4]} rows of q4_K and {rows[6]} of q6_K, {blocks} blocks: {bad} failures ({nan} not finite, {outside} outside the bound, {far} within it but too far from upstream); worst error / bound {worst[4]:.3f} and {worst[6]:.3f}; "
      f"largest |ours - upstream| / mass {gap_worst:.3g}; {same} rows equal upstream's in each bit; upstream is outside our bound in {past}")
sys.exit(bad != 0)
