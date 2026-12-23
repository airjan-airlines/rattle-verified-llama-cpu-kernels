"""mutants/run.py [ID...]: tries the unchanged proofs on each mutant (`rr dev`, then `--proved` if that accepts it) and
fuzzes it against the specs' clauses. Copies go to build/rms_norm/mutants/ID/rms_norm. "control" is the unmutated crate."""
import os, shutil, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); crate = os.path.dirname(here); root = os.path.dirname(os.path.dirname(crate))
build = f"{root}/build/rms_norm/mutants"
# Each mutant: (text, replacement, which of its places: 0 the first, -1 the last, None if it must occur once)
SQ64 = "let square = MaybeNan::<f64>::new(wide) * MaybeNan::<f64>::new(wide);"
SQ32 = "let square = MaybeNan::<f32>::new(x[i]) * MaybeNan::<f32>::new(x[i]);"
MEAN64 = "let mean = sum / MaybeNan::<f64>::new(x.len() as f64);"
MEAN32 = "let quotient = sum / MaybeNan::<f64>::new(x.len() as f64);"
UNDER64 = "let under = mean + MaybeNan::<f64>::new(floor);"
UNDER32 = "let under = mean + MaybeNan::<f32>::new(eps);"
INV64, INV32 = "MaybeNan::<f64>::new(1.0) / root", "MaybeNan::<f32>::new(1.0) / root"
WHILE = "while i < x.len() {\n        "
P64 = "let product = MaybeNan::<f64>::new(wide) * scale;"
P32 = "let product = MaybeNan::<f32>::new(x[i]) * scale;"
PIN = "let product = MaybeNan::<f32>::new(y[i]) * scale;"
SCALED = "let scaled = MaybeNan::<f32>::new(x[i]) * scale;"
PMUL = "let product = scaled * MaybeNan::<f32>::new(w[i]);"
STORE64 = "y[i] = f32::from_bits(nearest.to_bits());"
STORE = "y[i] = f32::from_bits(product.to_bits());"   # rms_norm_f32, in place, mul
WIDE = "let wide: f64 = FloatCast::cast(x[i]);\n        "
M = {
 "control": ("", "", None),
 # f64
 "missing_eps": (UNDER64, "let _gone = floor;\n    let under = mean;", None),
 "minus_eps": (UNDER64, UNDER64.replace("+", "-"), None),
 "missing_sqrt": ("let root = under.sqrt();\n    " + INV64, "let root = under;\n    " + INV64, None),
 "sum_for_mean": (MEAN64, "let mean = sum;", None),
 "n_plus_one": (MEAN64, MEAN64.replace("x.len()", "(x.len() + 1)"), None),
 "n_minus_one": (MEAN64, MEAN64.replace("x.len()", "(x.len() - 1)"), None),
 "not_inverted": (INV64, "root", None),
 "sum_of_values": (SQ64, "let square = MaybeNan::<f64>::new(wide);", None),
 "square_plus": (SQ64, SQ64.replace("*", "+"), None),
 "sum_minus": ("sum = sum + square;", "sum = sum - square;", None),
 "sum_overwritten": ("sum = sum + square;", "sum = square;", None),
 "sum_starts_at_1": ("let mut sum = MaybeNan::<f64>::new(0.0);", "let mut sum = MaybeNan::<f64>::new(1.0);", 0),
 "sum_last_dropped": (WHILE + WIDE + SQ64, WHILE.replace("i < x", "i + 1 < x") + WIDE + SQ64, None),
 "sum_first_dropped": ("let mut i = 0;\n    " + WHILE + WIDE + SQ64, "let mut i = 1;\n    " + WHILE + WIDE + SQ64, None),
 "output_last_dropped": (WHILE + WIDE + P64, WHILE.replace("i < x", "i + 1 < x") + WIDE + P64, None),
 "output_index_0": (WIDE + P64, WIDE.replace("x[i]", "x[0]") + P64, None),
 "returns_x": (STORE64, "let _gone = nearest;\n        y[i] = x[i];", None),
 "returns_zero": (STORE64, "let _gone = nearest;\n        y[i] = 0.0;", None),
 "negated": (STORE64, "y[i] = -f32::from_bits(nearest.to_bits());", None),
 "divided": (P64, P64.replace("*", "/"), None),
 # upstream's steps
 "f32_missing_eps": (UNDER32, "let _gone = eps;\n    let under = mean;", None),
 "f32_missing_sqrt": ("let root = under.sqrt();\n    " + INV32, "let root = under;\n    " + INV32, None),
 "f32_sum_for_mean": (MEAN32, "let quotient = sum;", None),
 "f32_n_plus_one": (MEAN32, MEAN32.replace("x.len()", "(x.len() + 1)"), None),
 "f32_sum_last_dropped": (WHILE + SQ32, WHILE.replace("i < x", "i + 1 < x") + SQ32, None),
 "f32_square_times_x0": (SQ32, "let square = MaybeNan::<f32>::new(x[i]) * MaybeNan::<f32>::new(x[0]);", None),
 "f32_output_last_dropped": (WHILE + P32, WHILE.replace("i < x", "i + 1 < x") + P32, None),
 "f32_returns_x": (STORE, "let _gone = product;\n        y[i] = x[i];", 0),
 "in_place_last_dropped": ("while i < y.len() {", "while i + 1 < y.len() {", None),
 "in_place_twice": (PIN, "let product = MaybeNan::<f32>::new(y[i]) * scale * scale;", None),
 "mul_weight_dropped": (PMUL, "let _gone = w[i];\n        let product = scaled;", None),
 "mul_weight_added": (PMUL, PMUL.replace("*", "+"), None),
 "mul_weight_index_0": (PMUL, PMUL.replace("w[i]", "w[0]"), None),
 "mul_last_dropped": (WHILE + SCALED, WHILE.replace("i < x", "i + 1 < x") + SCALED, None),
 "mul_returns_zero": (STORE, "let _gone = product;\n        y[i] = 0.0;", -1),
 # these compute the same numbers or stay within the bound
 "same_sum_order": ("sum = sum + square;", "sum = square + sum;", None),
 "same_product_order": (P32, "let product = scale * MaybeNan::<f32>::new(x[i]);", None),
 "within_f64_as_f32_steps": ("let scale = inverse_rms_f32(x, eps);", "let scale: MaybeNan<f32> = FloatCast::cast(inverse_rms(x, eps));", 0),
}
def run(command, **more): p = subprocess.run(command, capture_output=True, text=True, **more); return p.returncode, p.stdout + p.stderr
def one(name):
    old, new, place = M[name]; text = open(f"{crate}/src/main.rt").read()
    if old:
        assert text.count(old) == 1 or place is not None and old in text, (name, text.count(old))
        i = text.rindex(old) if place == -1 else text.index(old); text = text[:i] + new + text[i + len(old):]
    d = f"{build}/{name}/rms_norm"; shutil.rmtree(f"{build}/{name}", ignore_errors=True); os.makedirs(d + "/src")
    for f in ("specs", "proofs"): shutil.copytree(f"{crate}/{f}", f"{d}/{f}")
    open(d + "/src/main.rt", "w").write(text)
    code, log = run([f"{root}/toolchain/rr", "dev", f"{build}/{name}", "rms_norm"], env=dict(os.environ, RR_MEM="3g"))
    open(f"{build}/{name}/dev.log", "w").write(log)
    errors = [l.strip() for l in log.splitlines() if l.startswith(("error", "    goal"))]
    proofs = "accepted" if code == 0 else "refused" if "] exit 1," in log else "NO ANSWER"
    if code == 0:
        code, log = run([f"{crate}/prove.sh", f"{build}/{name}", "rms_norm"]); open(f"{build}/{name}/proved.log", "w").write(log)
        proofs = "PROVED" if code == 0 else "refused by --proved"
    code, log = run([f"{crate}/fuzz/run.sh", "7", "20", d + "/src/main.rt"], env=dict(os.environ, TAG="_" + name))
    open(f"{build}/{name}/fuzz.log", "w").write(log)
    fails = [l for l in log.splitlines() if l.startswith("FAIL ")]
    ran = "ALL CLAUSES HOLD" in log or fails
    shutil.rmtree(f"{root}/build/rms_norm/fuzz_{name}", ignore_errors=True)
    row = [name, proofs, ("holds, not upstream's bits" if "NOT UPSTREAM" in log else "holds") if "ALL CLAUSES HOLD" in log else "BROKEN" if ran else "NO ANSWER", errors[0][:130] if errors else "", fails[0][:170] if fails else ""]
    print("\t".join(row), flush=True)
    with open(f"{here}/results.tsv", "a") as f: f.write("\t".join(row) + "\n")
if not sys.argv[1:]: open(f"{here}/results.tsv", "w").close()
for n in sys.argv[1:] or M: one(n)
