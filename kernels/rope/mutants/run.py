"""mutants/run.py [ID...]: tries the unchanged proofs on each mutant (`rr dev`, then `--proved` if that accepts it) and
fuzzes it against the specs' clauses. Copies go to build/rope/mutants/ID/rope. "control" is the unmutated crate."""
import os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__)); crate = os.path.dirname(here); root = os.path.dirname(os.path.dirname(crate))
build = f"{root}/build/rope/mutants"
FIRST = "let first = a * cosine - b * sine;"
SECOND = "let second = a * sine + b * cosine;"
CS = "    (c, s)\n}"
FILL = "    while k < frequencies.len() {"
STORE = "        table[2 * k] = c;\n        table[2 * k + 1] = s;\n"
OUT = "    while k < x.len() / 2 {\n        let (y0, y1) = rotate_pair(x[2 * k], x[2 * k + 1], table[2 * k], table[2 * k + 1]);\n        y[2 * k] = y0;\n        y[2 * k + 1] = y1;\n"
PLACE = OUT.replace("        y[", "        x[")
LESS = lambda t: t.replace("while k <", "while k + 1 <")
PAIR = "rotate_pair(x[2 * k], x[2 * k + 1], table[2 * k], table[2 * k + 1])"
M = {
 "control": ("", ""),
 "sine_sign": (FIRST, FIRST.replace(" - ", " + ")),
 "backward": (SECOND, SECOND.replace("a * sine + b * cosine", "b * cosine - a * sine")),
 "sin_cos_swapped": (FIRST + "\n    " + SECOND, "let first = a * sine - b * cosine;\n    let second = a * cosine + b * sine;"),
 "first_from_second": (SECOND, "let second = first * sine + b * cosine;"),
 "x1_dropped": (FIRST, "let first = a * cosine;"),
 "outputs_swapped": ("    (f32::from_bits(first.to_bits()), f32::from_bits(second.to_bits()))", "    (f32::from_bits(second.to_bits()), f32::from_bits(first.to_bits()))"),
 "zeros": ("    (f32::from_bits(first.to_bits()), f32::from_bits(second.to_bits()))", "    let _gone = (first, second);\n    (0.0, 0.0)"),
 "zeros_named": ("    (f32::from_bits(first.to_bits()), f32::from_bits(second.to_bits()))", "    (f32::from_bits(first.to_bits() & 0), f32::from_bits(second.to_bits() & 0))"),
 "products_turned": (FIRST, "let first = cosine * a - sine * b;"),
 "sum_turned": (SECOND, "let second = b * cosine + a * sine;"),
 "table_swapped": (CS, "    (s, c)\n}"),
 "table_sine_negated": (CS, "    (c, -s)\n}"),
 "table_constant": (CS, "    let _gone = (c, s);\n    (1.0, 0.0)\n}"),
 "angle_sum": ("whole * MaybeNan::<f64>::new(frequency)", "whole + MaybeNan::<f64>::new(frequency)"),
 "angle_in_f32": ("    let (sine, cosine) = theta.sin_cos();", "    let narrow: f32 = FloatCast::cast(theta);\n    let theta: f64 = FloatCast::cast(narrow);\n    let (sine, cosine) = theta.sin_cos();"),
 "fill_last_dropped": (FILL, FILL.replace("while k <", "while k + 1 <")),
 "fill_first_frequency": ("table_pair(position, frequencies[k])", "table_pair(position, frequencies[0])"),
 "fill_stored_swapped": (STORE, STORE.replace("= c;", "= s;", 1).replace("+ 1] = s;", "+ 1] = c;")),
 "rotate_last_dropped": (OUT, LESS(OUT)),
 "rotate_first_dropped": (OUT, OUT.replace("    while", "    k = 1;\n    while", 1)),
 "rotate_wrong_pair": (OUT, OUT.replace("x[2 * k + 1]", "x[2 * (k / 2) + 1]", 1)),
 "rotate_first_angle": (OUT, OUT.replace("table[2 * k]", "table[0]").replace("table[2 * k + 1]", "table[1]")),
 "rotate_neox_pairs": (OUT, OUT.replace("x[2 * k], x[2 * k + 1]", "x[k], x[k + x.len() / 2]").replace("y[2 * k] =", "y[k] =").replace("y[2 * k + 1] =", "y[k + x.len() / 2] =")),
 "place_overwritten": (PLACE, PLACE.replace("(y0, y1) = " + PAIR + ";\n        x[2 * k] = y0;\n", "(y0, _) = " + PAIR + ";\n        x[2 * k] = y0;\n        let (_, y1) = " + PAIR + ";\n")),
 "place_last_dropped": (PLACE, LESS(PLACE)),
 "place_next_pair": (PLACE, PLACE.replace("rotate_pair(x[2 * k],", "rotate_pair(x[2 * (k + 1) % x.len()],")),
 "rope_table_unfilled": ("    fill_table(table, position, frequencies);\n    rotate(y, x, table);", "    rotate(y, x, table);\n    fill_table(table, position, frequencies);"),
 "rope_twice": ("    rotate_in_place(x, table);", "    rotate_in_place(x, table);\n    rotate_in_place(x, table);"),
}
def run(command, **more): p = subprocess.run(command, capture_output=True, text=True, **more); return p.returncode, p.stdout + p.stderr
def one(name):
    old, new = M[name]; text = open(f"{crate}/src/main.rt").read()
    if old: assert text.count(old) == 1, (name, text.count(old)); assert old != new, name; text = text.replace(old, new)
    d = f"{build}/{name}/rope"; shutil.rmtree(f"{build}/{name}", ignore_errors=True); os.makedirs(d + "/src")
    for f in ("specs", "proofs"): shutil.copytree(f"{crate}/{f}", f"{d}/{f}")
    open(d + "/src/main.rt", "w").write(text)
    def judge():  # one at a time, since `dev` runs of one NAME share a cache
        code, log = run([f"{root}/toolchain/rr", "dev", f"{build}/{name}", "rope"], env=dict(os.environ, RR_MEM="3g"))
        open(f"{build}/{name}/dev.log", "w").write(log)
        errors = [l.strip() for l in log.splitlines() if l.startswith(("error", "    goal"))]
        proofs = "accepted by dev" if code == 0 else "refused" if "] exit 1," in log else "NO ANSWER"
        return proofs, errors
    def fuzz():
        code, log = run([f"{crate}/fuzz/run.sh", "7", "160", d + "/src/main.rt"], env=dict(os.environ, TAG="_" + name))
        open(f"{build}/{name}/fuzz.log", "w").write(log)
        fails = [l for l in log.splitlines() if l.startswith("FAIL ")]
        return "holds" if code == 0 and "ALL CLAUSES HOLD" in log else "BROKEN" if fails else "NO ANSWER", fails
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.submit(judge), pool.submit(fuzz); (proofs, errors), (kept, fails) = a.result(), b.result()
    if proofs == "accepted by dev":
        code, log = run([f"{crate}/prove.sh", f"{build}/{name}", "rope"]); open(f"{build}/{name}/proved.log", "w").write(log)
        proofs = "PROVED" if code == 0 else "refused by --proved"
    row = [name, proofs, kept, errors[0][:130] if errors else "", fails[0][:120] if fails else ""]
    print("\t".join(row), flush=True)
    with open(f"{here}/results.tsv", "a") as f: f.write("\t".join(row) + "\n")
if __name__ == "__main__":
    if not sys.argv[1:]: open(f"{here}/results.tsv", "w").close()
    for n in sys.argv[1:] or M: one(n)
