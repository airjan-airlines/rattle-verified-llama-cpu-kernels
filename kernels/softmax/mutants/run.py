"""mutants/run.py [ID...]: tries the unchanged proofs on each mutant (`rr dev`, then `--proved` if that accepts it) and
fuzzes it against the specs' clauses. Copies go to build/softmax/mutants/ID/silu. "control" is the unmutated crate."""
import os, shutil, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); crate = os.path.dirname(here); root = os.path.dirname(os.path.dirname(crate))
build = f"{root}/build/softmax/mutants"
MAX = "if !(max > v)"
LMAX = "    let mut max = f32::NEG_INFINITY;\n    let mut i = 0;\n    while i < x.len()"
BELOW = "MaybeNan::<f64>::new(wide) - MaybeNan::<f64>::new(top)"
CAST = "    FloatCast::cast(exact)\n"
SUM = "MaybeNan::<f64>::new(0.0)"
ADD = "sum = sum + MaybeNan::<f64>::new(wide);"
STORE = "        y[i] = v;\n"
POWER = "power(x[i], max)"
ONE = "MaybeNan::<f64>::new(1.0) / MaybeNan::<f64>::new(sum)"
PART = "    f32::from_bits(nearest.to_bits())\n"
SCALE = "y[i] = y[i].mul(v);"
SCORE = "x[i].mul(scale).add(mask[i])"
SLOOP = "    let mut i = 0;\n    while i < x.len() {\n        w[i]"
M = {
 "control": ("", ""),
 "max_not_subtracted": (BELOW, "MaybeNan::<f64>::new(wide)"),
 "wrong_sign": (BELOW, "MaybeNan::<f64>::new(top) - MaybeNan::<f64>::new(wide)"),
 "no_division": (PART, "    let _gone = nearest;\n    1.0\n"),
 "sum_without_last": (ADD, "if i + 1 < x.len() {\n            " + ADD + "\n        }"),
 "sum_from_1": (SUM, SUM.replace("0.0", "1.0")),
 "last_not_written": (STORE, "        if i + 1 < x.len() {\n            y[i] = v;\n        }\n"),
 "last_not_scaled": ("0..y.len()", "1..y.len()"),
 "masked_gets_weight": (CAST, "    let r: f32 = FloatCast::cast(exact);\n    if x == f32::NEG_INFINITY {\n        0.000001\n    } else {\n        r\n    }\n"),
 "masked_gets_least_float": (CAST, "    let r: f32 = FloatCast::cast(exact);\n    if x == f32::NEG_INFINITY {\n        f32::from_bits(1)\n    } else {\n        r\n    }\n"),
 "power_index_even": (POWER, "power(x[i / 2 * 2], max)"),
 "power_index_0": (POWER, "power(x[0], max)"),
 "smallest": (MAX, "if !(max < v)"),
 "max_skips_first": (LMAX, LMAX.replace("i = 0", "i = 1")),
 "max_skips_last": (LMAX, LMAX.replace("i < x", "i + 1 < x")),
 "all_zeros": (SCALE, "y[i] = 0.0;"),
 "all_ones": (SCALE, "y[i] = 1.0;"),
 "sum_for_part": (ONE, "MaybeNan::<f64>::new(sum) / MaybeNan::<f64>::new(1.0)"),
 "nan_to_zero": (PART, "    let r = f32::from_bits(nearest.to_bits());\n    if r.is_nan() {\n        0.0\n    } else {\n        r\n    }\n"),
 "small_flushed": (CAST, "    let r: f32 = FloatCast::cast(exact);\n    if r < 0.000000001 {\n        0.0\n    } else {\n        r\n    }\n"),
 "scale_dropped": (SCORE, "x[i].add(mask[i])"),
 "mask_dropped": (SCORE, "x[i].mul(scale)"),
 "mask_index_0": (SCORE, "x[i].mul(scale).add(mask[0])"),
 "scale_after_mask": (SCORE, "x[i].add(mask[i]).mul(scale)"),
 "scores_last_dropped": (SLOOP, SLOOP.replace("i < x", "i + 1 < x")),
 "mask_ignored": ("softmax(y, w);", "softmax(y, x);"),
 "f32_subtraction": (BELOW, "MaybeNan::<f64>::new(FloatCast::cast(f32::from_bits((MaybeNan::<f32>::new(x) - MaybeNan::<f32>::new(max)).to_bits())))"),
 "sum_order": (ADD, "sum = MaybeNan::<f64>::new(wide) + sum;"),
 "product_order": (SCALE, "y[i] = v.mul(y[i]);"),
 "max_strict": (MAX, "if v > max"),
 "masked_short_cut": (CAST, "    let r: f32 = FloatCast::cast(exact);\n    if x == f32::NEG_INFINITY {\n        0.0\n    } else {\n        r\n    }\n"),
}
M["last_not_scaled"] = ("for i in 0..y.len() {\n        " + SCALE, "for i in 0..y.len() {\n        if i + 1 < y.len() {\n            " + SCALE + "\n        }")
def run(command, **more): p = subprocess.run(command, capture_output=True, text=True, **more); return p.returncode, p.stdout + p.stderr
def one(name):
    old, new = M[name]; text = open(f"{crate}/src/main.rt").read()
    if old: assert text.count(old) == 1, (name, text.count(old)); text = text.replace(old, new)
    d = f"{build}/{name}/softmax"; shutil.rmtree(f"{build}/{name}", ignore_errors=True); os.makedirs(d + "/src")
    for f in ("specs", "proofs"): shutil.copytree(f"{crate}/{f}", f"{d}/{f}")
    open(d + "/src/main.rt", "w").write(text)
    code, log = run([f"{root}/toolchain/rr", "dev", f"{build}/{name}", "softmax"], env=dict(os.environ, RR_MEM="3g"))
    open(f"{build}/{name}/dev.log", "w").write(log)
    errors = [l.strip() for l in log.splitlines() if l.startswith(("error", "    goal"))]
    proofs = "accepted" if code == 0 else "refused" if "] exit 1," in log else "NO ANSWER"
    if code == 0:
        code, log = run([f"{crate}/prove.sh", f"{build}/{name}", "softmax"]); open(f"{build}/{name}/proved.log", "w").write(log)
        proofs = "PROVED" if code == 0 else "refused by --proved"
    code, log = run([f"{crate}/fuzz/run.sh", "7", "small", d + "/src/main.rt"], env=dict(os.environ, TAG="_" + name))
    open(f"{build}/{name}/fuzz.log", "w").write(log)
    fails = [l for l in log.splitlines() if l.startswith("FAIL ")]
    ran = "ALL CLAUSES HOLD" in log or fails
    if name != "control": shutil.rmtree(f"{root}/build/softmax/fuzz_{name}", ignore_errors=True)
    row = [name, proofs, "holds" if code == 0 else f"BROKEN" if ran else "NO ANSWER", errors[0][:130] if errors else "", fails[0][:170] if fails else ""]
    print("\t".join(row), flush=True)
    with open(f"{here}/results.tsv", "a") as f: f.write("\t".join(row) + "\n")
if not sys.argv[1:]: open(f"{here}/results.tsv", "w").close()
for n in sys.argv[1:] or M: one(n)
