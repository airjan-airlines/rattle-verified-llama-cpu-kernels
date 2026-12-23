#!/usr/bin/env python3
"""mutants/run.py [ID]...: for each mutant, the prover's trial with the proofs unchanged, and the fuzzer.

The first, `control`, is the unmutated text. Copies go to build/elementwise/mutants. Each differs from src/main.rt
in one place. Results go to mutants/results.tsv.
"""
import os, re, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); CRATE = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(CRATE)); OUT = ROOT + "/build/elementwise/mutants"
ADD, MUL, SCALE = "z[i] = x[i].add(y[i]);", "z[i] = x[i].mul(y[i]);", "y[i] = y[i].mul(v);"
INADD, INMUL = "z[i] = z[i].add(y[i]);", "z[i] = z[i].mul(y[i]);"
BEFORE = "if i == 0 { 0 } else { i - 1 }"
RANGE = "for i in 0..z.len() {"
FLUSH = "let r = x[i].add(y[i]); z[i] = if r.abs() < 1.17549435e-38 { 0.0 } else { r };"
# ID, function, text there, replacement. The function's name picks which occurrence.
MUTANTS = [
    ("control", "add", ADD, ADD),
    ("add_sub", "add", ADD, "z[i] = x[i].sub(y[i]);"),
    ("add_mul", "add", ADD, "z[i] = x[i].mul(y[i]);"),
    ("add_x_twice", "add", ADD, "z[i] = x[i].add(x[i]);"),
    ("add_y_twice", "add", ADD, "z[i] = y[i].add(y[i]);"),
    ("add_old_z", "add", ADD, "z[i] = z[i].add(y[i]);"),
    ("add_zero", "add", ADD, "z[i] = 0.0;"),
    ("add_negated", "add", ADD, "z[i] = -(x[i].add(y[i]));"),
    ("add_flushed", "add", ADD, FLUSH),
    ("add_plus_zero", "add", ADD, "z[i] = x[i].add(y[i]).add(0.0);"),
    ("add_saturated", "add", ADD, "z[i] = x[i].add(y[i]).min(f32::MAX);"),
    ("add_next_index", "add", ADD, "z[i] = x[(i + 1) % z.len()].add(y[i]);"),
    ("add_last_dropped", "add", RANGE, "for i in 0..z.len().saturating_sub(1) {"),
    ("add_first_dropped", "add", RANGE, "for i in 1..z.len() {"),
    ("add_rest_dropped", "add", RANGE, "for i in 0..z.len() / 8 * 8 {"),
    ("add_swapped", "add", ADD, "z[i] = y[i].add(x[i]);"),
    ("mul_add", "mul", MUL, "z[i] = x[i].add(y[i]);"),
    ("mul_div", "mul", MUL, "z[i] = x[i].div(y[i]);"),
    ("mul_x_twice", "mul", MUL, "z[i] = x[i].mul(x[i]);"),
    ("mul_zero", "mul", MUL, "z[i] = 0.0;"),
    ("mul_abs", "mul", MUL, "z[i] = x[i].mul(y[i]).abs();"),
    ("mul_fused_zero", "mul", MUL, "z[i] = x[i].mul_add(y[i], 0.0);"),
    ("mul_accumulated", "mul", MUL, "z[i] = x[i].mul_add(y[i], z[i]);"),
    ("mul_last_dropped", "mul", RANGE, "for i in 0..z.len().saturating_sub(1) {"),
    ("mul_swapped", "mul", MUL, "z[i] = y[i].mul(x[i]);"),
    ("scale_skipped", "scale", SCALE, "y[i] = y[i].mul(1.0);"),
    ("scale_add", "scale", SCALE, "y[i] = y[i].add(v);"),
    ("scale_div", "scale", SCALE, "y[i] = y[i].div(v);"),
    ("scale_twice", "scale", SCALE, "y[i] = y[i].mul(v).mul(v);"),
    ("scale_v_squared", "scale", SCALE, "y[i] = v.mul(v);"),
    ("scale_first", "scale", SCALE, "y[i] = y[0].mul(v);"),
    ("scale_last_dropped", "scale", "for i in 0..y.len() {", "for i in 0..y.len().saturating_sub(1) {"),
    ("scale_swapped", "scale", SCALE, "y[i] = v.mul(y[i]);"),
    ("inadd_sub", "add_inplace", INADD, "z[i] = z[i].sub(y[i]);"),
    ("inadd_untouched", "add_inplace", INADD, "z[i] = z[i];"),
    ("inadd_twice", "add_inplace", INADD, "z[i] = z[i].add(y[i]).add(y[i]);"),
    ("inadd_z_twice", "add_inplace", INADD, "z[i] = z[i].add(z[i]);"),
    ("inadd_overwritten", "add_inplace", INADD, "z[i] = z[%s].add(y[i]);" % BEFORE),
    ("inadd_z_next", "add_inplace", INADD, "z[i] = z[(i + 1) % z.len()].add(y[i]);"),
    ("inadd_y_next", "add_inplace", INADD, "z[i] = z[i].add(y[(i + 1) % y.len()]);"),
    ("inadd_plus_zero", "add_inplace", INADD, "z[i] = z[i].add(y[i]).add(0.0);"),
    ("inadd_last_dropped", "add_inplace", RANGE, "for i in 0..z.len().saturating_sub(1) {"),
    ("inadd_first_dropped", "add_inplace", RANGE, "for i in 1..z.len() {"),
    ("inadd_swapped", "add_inplace", INADD, "z[i] = y[i].add(z[i]);"),
    ("inmul_add", "mul_inplace", INMUL, "z[i] = z[i].add(y[i]);"),
    ("inmul_zero", "mul_inplace", INMUL, "z[i] = 0.0;"),
    ("inmul_twice", "mul_inplace", INMUL, "z[i] = z[i].mul(y[i]).mul(y[i]);"),
    ("inmul_z_twice", "mul_inplace", INMUL, "z[i] = z[i].mul(z[i]);"),
    ("inmul_overwritten", "mul_inplace", INMUL, "z[i] = z[%s].mul(y[i]);" % BEFORE),
    ("inmul_y_before", "mul_inplace", INMUL, "z[i] = z[i].mul(y[%s]);" % BEFORE),
    ("inmul_fused_zero", "mul_inplace", INMUL, "z[i] = z[i].mul_add(y[i], 0.0);"),
    ("inmul_last_dropped", "mul_inplace", RANGE, "for i in 0..z.len().saturating_sub(1) {"),
    ("inmul_swapped", "mul_inplace", INMUL, "z[i] = y[i].mul(z[i]);"),
]

def mutate(text, function, old, new):
    at = text.index("pub fn vec_%s_f32" % function)
    end = text.index("\n}\n", at)
    assert text.count(old, at, end) == 1, (function, old)
    text = text[:at] + text[at:end].replace(old, new) + text[end:]
    return text.replace("use core::ops::{Add, Mul};", "use core::ops::{Add, Div, Mul, Sub};")

def main():
    source = open(CRATE + "/src/main.rt").read()
    wanted = sys.argv[1:]; path = HERE + "/results.tsv"
    done = {}
    if os.path.exists(path):
        done = dict(l.rstrip("\n").split("\t", 1) for l in open(path) if "\t" in l)
    for name, function, old, new in MUTANTS:
        if wanted and name not in wanted: continue
        top = OUT + "/" + name; crate = top + "/elementwise"
        shutil.rmtree(top, ignore_errors=True); os.makedirs(crate + "/src")
        for part in ("specs", "proofs"): shutil.copytree(CRATE + "/" + part, crate + "/" + part)
        open(crate + "/src/main.rt", "w").write(mutate(source, function, old, new))
        run = subprocess.run([ROOT + "/toolchain/rr", "dev", top, "elementwise"], capture_output=True, text=True)
        open(top + "/dev.log", "w").write(run.stdout + run.stderr)
        errors = [l for l in (run.stdout + run.stderr).splitlines() if l.startswith("error")]
        fuzz = subprocess.run([CRATE + "/fuzz/run.sh", "1", "994", crate + "/src/main.rt"], capture_output=True, text=True,
                              env=dict(os.environ, TAG="_mutant"))
        log = fuzz.stdout + fuzz.stderr; open(top + "/fuzz.log", "w").write(log)
        wrong = re.search(r"wrong (\d+)$", log, re.M); first = re.search(r"^case .*", log, re.M)
        done[name] = "\t".join([function, new, "exit %d" % run.returncode, (errors or ["-"])[0][:160],
            "wrong " + wrong.group(1) if wrong else "no result", first.group(0) if first else "-"])
        print(name, done[name], sep="\t", flush=True)
        order = [m[0] for m in MUTANTS]
        with open(path, "w") as f:
            for key in sorted(done, key=order.index): f.write(key + "\t" + done[key] + "\n")
main()
