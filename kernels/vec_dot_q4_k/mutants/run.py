"""mutants/run.py [ID...]: for each mutant, tries the proofs (`rr dev`) and fuzzes it against the oracle and exact arithmetic.
Copies go to build/vec_dot_q4_k/mutants/ID/vec_dot_q4_k. "control" is the unmutated crate."""
import os, shutil, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__)); crate = os.path.dirname(here); root = os.path.dirname(os.path.dirname(crate))
build = f"{root}/build/vec_dot_q4_k/mutants"
M = {
 "control": ("", ""),
 "low_nibble_high": ("a[at] = q4[i] & 15;", "a[at] = q4[i] >> 4;"),
 "nibbles_swapped_place": ("a[at + 32] = q4[i] >> 4;", "a[at + 32] = q4[i] & 15;"),
 "nibble_shift_3": ("q4[i] >> 4", "q4[i] >> 3"),
 "nibble_mask_7": ("q4[i] & 15", "q4[i] & 7"),
 "scale_mask_1f": ("let s0 = u0 & 0x3f3f3f3f;", "let s0 = u0 & 0x1f1f1f1f;"),
 "min_top_bits_shift": ("(((u1 >> 6) & 0x03030303) << 4)", "(((u1 >> 5) & 0x03030303) << 4)"),
 "scales_and_mins_top_swapped": ("(((u0 >> 6) & 0x03030303) << 4)", "(((u1 >> 6) & 0x03030303) << 4)"),
 "scale_index_off_by_one": ("scales[i / 32]", "scales[(i / 32 + 1) % 8]"),
 "min_index_mod": ("mins[j / 2]", "mins[j % 8]"),
 "last_quant_dropped": ("while i < 256 {", "while i < 255 {"),
 "last_bsum_dropped": ("while j < 16 {", "while j < 15 {"),
 "first_quant_twice": ("(q8[i] as i32 * a[i] as i32)", "(q8[i / 2 * 2] as i32 * a[i] as i32)"),
 "mins_dropped": ("        sumf -= product(a.dmin, b.d, mins);\n", "        let _gone = product(a.dmin, b.d, mins);\n"),
 "mins_added": ("sumf -= product", "sumf += product"),
 "last_block_skipped": ("while i < x.len() {", "while i + 1 < x.len() {"),
 "first_block_skipped": ("    let mut i = 0usize;\n    while i < x.len()", "    let mut i = 1usize;\n    while i < x.len()"),
 "same_activations": ("let b = &y[i];", "let b = &y[0];"),
 "returns_zero": ("    sumf + sums\n", "    0.0\n"),
 "returns_sums_only": ("    sumf + sums\n", "    sums\n"),
 "d_for_dmin": ("product(a.dmin, b.d, mins)", "product(a.d, b.d, mins)"),
 "scale_dropped": ("d * dy * nearest(s)", "dy * nearest(s)"),
 "sum_order": ("    sumf + sums\n", "    sums + sumf\n"),
 "product_order": ("d * dy * nearest(s)", "d * (dy * nearest(s))"),
}
def one(name):
    old, new = M[name]; text = open(f"{crate}/src/main.rt").read()
    if old: assert text.count(old) == 1, (name, text.count(old)); text = text.replace(old, new)
    d = f"{build}/{name}/vec_dot_q4_k"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d + "/src")
    for f in ("specs", "proofs"): shutil.copytree(f"{crate}/{f}", f"{d}/{f}")
    open(d + "/src/main.rt", "w").write(text)
    p = subprocess.run([f"{root}/toolchain/rr", "dev", f"{build}/{name}", "vec_dot_q4_k"], capture_output=True, text=True)
    log = p.stdout + p.stderr; open(f"{build}/{name}/dev.log", "w").write(log)
    errors = [l for l in log.splitlines() if l.startswith(("error", "    goal"))]
    f = subprocess.run([f"{crate}/fuzz/run.sh", "7", "400", d + "/src/main.rt"], capture_output=True, text=True, env=dict(os.environ, TAG="_" + name))
    last = (f.stdout.strip().splitlines() or [f.stderr.strip()[-200:]])[-1]
    print(f"{name}\tproofs {'ACCEPTED' if p.returncode == 0 else 'refused' if '] exit 1,' in log else 'NO ANSWER'}\tfuzz {'passes' if f.returncode == 0 else 'FAILS'}\t{len(errors)} open: {errors[0][:150] if errors else ''}\t{last[:160]}", flush=True)
for n in sys.argv[1:] or M: one(n)
