"""Independent arithmetic for SPEC_AUDIT.md at 7e32cb0. No proof checker required."""
from fractions import Fraction as F
from math import exp
from struct import pack, unpack


def f32(x):
    return unpack("f", pack("f", x))[0]


def gamma(k):
    return F(k, 2**24 - k)


def row(bits, group, high, k, tiny):
    # For both layouts, d = 2^-10 and the Q4 minimum term vanishes.
    w = [F(1 if i < group else high, 1024) for i in range(256)]
    x = [F(-126 if i == 0 else 127 if i % 2 else -127, 128) for i in range(256)]
    # First peak is positive, so computed_scale = -128 and computed_d = -1/128.
    qs = [-128 * v for v in x]
    assert x[1] == max(map(abs, x)) and abs(x[0]) < x[1]
    assert all(q.denominator == 1 and abs(q) <= 127 for q in qs)
    assert all(-q / 128 == v for q, v in zip(qs, x))
    exact = sum(a * v for a, v in zip(w, x))
    assert exact == F(1, 2**17)
    wrong = -exact
    assert f32(wrong) == wrong
    mass = sum(a * abs(v) for a, v in zip(w, x))
    slip = max(map(abs, x)) / 254 * (1 + F(1, 2**13)) + F(127, 2**128)
    original = sum(w) * slip + gamma(1 + k) * (mass + sum(w) * slip) + tiny
    decoded = gamma(1 + k) * mass + tiny
    # One block with only one nonzero scaled integer sum.
    inner = gamma(1 + k) * abs(exact) + tiny
    assert inner < abs(wrong - exact) <= min(original, decoded)
    print(f"Q{bits} error {float(abs(wrong-exact)):.9g}, original {float(original):.9g}, "
          f"decoded {float(decoded):.9g}, inner {float(inner):.9g}")


if __name__ == "__main__":
    row(4, 32, 945, 4, F(3, 2**124))
    row(6, 16, 1024, 3, F(1, 2**121))
    n = 4096
    print("relative coefficients at n=4096")
    for name, value in [
        ("Q4", gamma(n // 256 + 4)), ("Q6", gamma(n // 256 + 3)),
        ("softmax", 2**-22 + 2**-34 + n * 2**-51),
        ("RMS f32", 9 * 2**-25 + 2**-40 + n * 2**-54),
        ("RMS f64", 2**-24 + (n + 10) * 2**-54),
        ("SiLU", 2**-24 + 2**-48), ("SwiGLU", 2**-23 + 2**-46),
    ]:
        print(name, f"{float(value):.9g}")
    assert 0 < exp(-110) / (4095 + exp(-110)) < 2**-150
    s = -110 / (1 + exp(110))
    assert f32(s) == 0 and abs(s * 2**127) < 2**-23
    print("SwiGLU exact target (approx)", s * 2**127)
    product = (2**24 + 2) * 1.5
    assert product - 3 * 2**23 == 3 and f32(product) - 3 * 2**23 == 4
    print("Q8 cutoff", 127 / 2**128)
