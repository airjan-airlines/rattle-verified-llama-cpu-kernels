"""mutants/run.py [ID...]: tries the unchanged proofs on each mutant (`rr dev`, then `--proved` if that accepts it) and
fuzzes it against the specs' clauses. Copies go to build/silu/mutants/ID/silu. "control" is the unmutated crate."""
import os, shutil, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); crate = os.path.dirname(here); root = os.path.dirname(os.path.dirname(crate))
build = f"{root}/build/silu/mutants"
SUM = "MaybeNan::<f64>::new(1.0) + MaybeNan::<f64>::new(power)"
QUOTIENT = "MaybeNan::<f64>::new(wide) / below"
RESULT = "    f32::from_bits(nearest.to_bits())\n"
PRODUCT = "MaybeNan::<f32>::new(silu(x)) * MaybeNan::<f32>::new(gate)"
GATED = "    f32::from_bits(product.to_bits())\n"
LOOP = "    let mut i = 0;\n    while i < x.len() {\n        y[i] = "
ONE, TWO = "silu(x[i]);", "gated(x[i], g[i]);"
M = {
 "control": ("", ""),
 "sign_of_x": ("(-wide).exp()", "wide.exp()"),
 "one_minus_exp": (SUM, SUM.replace("+", "-")),
 "one_dropped": (SUM, "MaybeNan::<f64>::new(power)"),
 "two_for_one": (SUM, SUM.replace("1.0", "2.0")),
 "product_for_quotient": (QUOTIENT, QUOTIENT.replace("/", "*")),
 "sigmoid": (QUOTIENT, "MaybeNan::<f64>::new(1.0) / below"),
 "returns_x": (RESULT, "    let _gone = nearest;\n    x\n"),
 "returns_zero": (RESULT, "    let _gone = nearest;\n    0.0\n"),
 "negated": (RESULT, "    -f32::from_bits(nearest.to_bits())\n"),
 "nan_to_zero": (RESULT, "    if x.is_nan() {\n        0.0\n    } else {\n        f32::from_bits(nearest.to_bits())\n    }\n"),
 "flush_small": (RESULT, "    if x < -88.0 {\n        0.0\n    } else {\n        f32::from_bits(nearest.to_bits())\n    }\n"),
 "relu_above_16": (RESULT, "    if x > 16.0 {\n        x\n    } else {\n        f32::from_bits(nearest.to_bits())\n    }\n"),
 "silu_last_dropped": (LOOP + ONE, LOOP.replace("i < x", "i + 1 < x") + ONE),
 "silu_first_skipped": (LOOP + ONE, LOOP.replace("i = 0", "i = 1") + ONE),
 "silu_index_0": (ONE, "silu(x[0]);"),
 "silu_index_even": (ONE, "silu(x[i / 2 * 2]);"),
 "gate_dropped": (PRODUCT, "MaybeNan::<f32>::new(silu(x))"),
 "gate_added": (PRODUCT, PRODUCT.replace("*", "+")),
 "bilinear": (PRODUCT, PRODUCT.replace("silu(x)", "x")),
 "arguments_swapped": (PRODUCT, "MaybeNan::<f32>::new(silu(gate)) * MaybeNan::<f32>::new(x)"),
 "gated_returns_zero": (GATED, "    let _gone = product;\n    0.0\n"),
 "gated_saturates": (GATED, "    let r = f32::from_bits(product.to_bits());\n    if r == f32::INFINITY {\n        f32::MAX\n    } else {\n        r\n    }\n"),
 "swiglu_last_dropped": (LOOP + TWO, LOOP.replace("i < x", "i + 1 < x") + TWO),
 "swiglu_gate_index_0": (TWO, "gated(x[i], g[0]);"),
 "swiglu_ungated": (TWO, "silu(x[i]);"),
 "sum_order": (SUM, "MaybeNan::<f64>::new(power) + MaybeNan::<f64>::new(1.0)"),
 "product_order": (PRODUCT, "MaybeNan::<f32>::new(gate) * MaybeNan::<f32>::new(silu(x))"),
}
def run(command, **more): p = subprocess.run(command, capture_output=True, text=True, **more); return p.returncode, p.stdout + p.stderr
def one(name):
    old, new = M[name]; text = open(f"{crate}/src/main.rt").read()
    if old: assert text.count(old) == 1, (name, text.count(old)); text = text.replace(old, new)
    d = f"{build}/{name}/silu"; shutil.rmtree(f"{build}/{name}", ignore_errors=True); os.makedirs(d + "/src")
    for f in ("specs", "proofs"): shutil.copytree(f"{crate}/{f}", f"{d}/{f}")
    open(d + "/src/main.rt", "w").write(text)
    code, log = run([f"{root}/toolchain/rr", "dev", f"{build}/{name}", "silu"], env=dict(os.environ, RR_MEM="3g"))
    open(f"{build}/{name}/dev.log", "w").write(log)
    errors = [l.strip() for l in log.splitlines() if l.startswith(("error", "    goal"))]
    proofs = "accepted" if code == 0 else "refused" if "] exit 1," in log else "NO ANSWER"
    if code == 0:
        code, log = run([f"{crate}/prove.sh", f"{build}/{name}", "silu"]); open(f"{build}/{name}/proved.log", "w").write(log)
        proofs = "PROVED" if code == 0 else "refused by --proved"
    code, log = run([f"{crate}/fuzz/run.sh", "7", "1048576", d + "/src/main.rt"], env=dict(os.environ, TAG="_" + name))
    open(f"{build}/{name}/fuzz.log", "w").write(log)
    fails = [l for l in log.splitlines() if l.startswith("FAIL ")]
    ran = "ALL CLAUSES HOLD" in log or fails
    row = [name, proofs, "holds" if code == 0 else f"BROKEN" if ran else "NO ANSWER", errors[0][:130] if errors else "", fails[0][:170] if fails else ""]
    print("\t".join(row), flush=True)
    with open(f"{here}/results.tsv", "a") as f: f.write("\t".join(row) + "\n")
if not sys.argv[1:]: open(f"{here}/results.tsv", "w").close()
for n in sys.argv[1:] or M: one(n)
