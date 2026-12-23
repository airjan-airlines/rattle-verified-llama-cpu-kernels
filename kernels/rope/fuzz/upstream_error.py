"""upstream_error.py LIB: how far upstream's f32 table, and this kernel's formula (transcribed to numpy: cos and sin in f64
of position * f64 frequency, rounded to f32), are from the cosine and sine of the true angle p * base^(-2k/n).
LIB is upstream.c built natively, so its cosf and powf are macOS's, not glibc's. mpmath at 200 bits is the truth."""
import sys, ctypes, numpy as np, mpmath as mp
mp.mp.prec = 200
up = ctypes.CDLL(sys.argv[1]); up.up_theta_scale.restype = ctypes.c_float
F = ctypes.c_float; ptr = lambda v: v.ctypes.data_as(ctypes.c_void_p)
rng = np.random.default_rng(5)
print("dim base positions | upstream worst (at p, k) | upstream rms | this kernel worst | rms")
for n in (64, 128):
    for base in (10000.0, 500000.0):
        ts = up.up_theta_scale(F(base), n)
        fm = [mp.mpf(base) ** (mp.mpf(-2 * k) / n) for k in range(n // 2)]; f = base ** (-2.0 * np.arange(n // 2) / n)
        for top in (512, 8192, 131072):
            ps = np.unique(np.concatenate([[1, top, top - 1], rng.integers(0, top + 1, 300)])); wu = wo = 0; at = None; su = so = 0.0; count = 0
            for p in ps:
                c = np.zeros(n, np.float32)
                up.up_cache_init(F(float(p)), F(1.0), None, ctypes.c_int64(n), F(1.0), ptr(c), F(1.0), F(ts))
                own = np.stack([np.cos(p * f), np.sin(p * f)], 1).astype(np.float32).ravel()
                for k in range(n // 2):
                    cs = mp.cos_sin(int(p) * fm[k])
                    for j in (0, 1):
                        t = float(cs[j]); eu = abs(float(c[2 * k + j]) - t); eo = abs(float(own[2 * k + j]) - t)
                        su += eu * eu; so += eo * eo; count += 1
                        if eu > wu: wu, at = eu, (int(p), k)
                        wo = max(wo, eo)
            print(f"{n} {base:.0f} <= {top} | {wu:.3g} = 2^{np.log2(wu):.1f} {at} | {np.sqrt(su / count):.2g} | {wo:.3g} = 2^{np.log2(wo):.2f} | {np.sqrt(so / count):.2g}", flush=True)
