#!/usr/bin/env python3
"""mutants/run.py [ID...]: one change to the body each, with contracts and proofs as they are. For each: does `rr dev` refuse
it, and is it by a goal or only because the proofs name a step that is gone; and does the fuzz test show a wrong output,
which is one outside the proved bound, not finite, or
further from llama.cpp's than the roundings of both allow. `--fuzz` redoes only the second. Results go to mutants/results.tsv."""
import concurrent.futures as cf, os, shutil, subprocess, sys, threading
from pathlib import Path
K = Path(__file__).resolve().parents[1]; ROOT = K.parents[1]; OUT = ROOT / "build/mul_row/mutants"; NAME = "mul_row"
ZERO = "    let mut z = 0usize;\n    while z < quants.len() { quants[z].bsums = [0; 16]; z += 1; }\n"
M = {
 "c00": ("control: no change", "", ""),
 "a01": ("q4: d and dmin swapped", "d: d, dmin: dmin }", "d: dmin, dmin: d }"),
 "a02": ("q4: dmin read from d's bytes", "load_half(w, at + 2)", "load_half(w, at)"),
 "a03": ("q4: scales from 1 byte early", "w[at + (4 + i)]", "w[at + (3 + i)]"),
 "a04": ("q4: quants from 1 byte early", "w[at + (16 + k)]", "w[at + (15 + k)]"),
 "a05": ("q4: the last scale byte isn't read", "while i < 12 {\n        scales[i] = w", "while i < 11 {\n        scales[i] = w"),
 "a06": ("q4: the last quant byte isn't read", "while k < 128 {\n        qs[k] = w", "while k < 127 {\n        qs[k] = w"),
 "a07": ("q4: the last block isn't read, so scratch is stale", "while b < blocks.len() {\n        blocks[b] = load_block_q4", "while b + 1 < blocks.len() {\n        blocks[b] = load_block_q4"),
 "a08": ("q4: the first block isn't read, so scratch is stale", "let mut b = 0usize;\n    while b < blocks.len() {\n        blocks[b] = load_block_q4", "let mut b = 1usize;\n    while b < blocks.len() {\n        blocks[b] = load_block_q4"),
 "a09": ("q4: block index off by one, around the end", "load_block_q4(w, b * 144)", "load_block_q4(w, (b + 1) % blocks.len() * 144)"),
 "a10": ("q4: blocks 143 bytes apart", "load_block_q4(w, b * 144)", "load_block_q4(w, b * 143)"),
 "a11": ("q4: the row isn't read", "    load_row_q4(w, weights);\n", ""),
 "a12": ("q4: x isn't quantized, so scratch is stale", "    quantize_row(x, quants);\n    vec_dot_q4", "    vec_dot_q4"),
 "a13": ("q4: bsums zeroed after quantizing", "    quantize_row(x, quants);\n    vec_dot_q4", "    quantize_row(x, quants);\n" + ZERO + "    vec_dot_q4"),
 "a14": ("q4: the dot product before the quantizing", "    quantize_row(x, quants);\n    vec_dot_q4(weights, quants)", "    let r = vec_dot_q4(weights, quants);\n    quantize_row(x, quants);\n    r"),
 "a15": ("q4: returns 0", "vec_dot_q4(weights, quants)\n}", "0.0 * vec_dot_q4(weights, quants)\n}"),
 "a16": ("q4: 1% too large", "vec_dot_q4(weights, quants)\n}", "1.01 * vec_dot_q4(weights, quants)\n}"),
 "b01": ("q6: d read 2 bytes early", "load_half(w, at + 208)", "load_half(w, at + 206)"),
 "b02": ("q6: low bits from 1 byte late", "ql[i] = w[at + i]", "ql[i] = w[at + (1 + i)]"),
 "b03": ("q6: high bits from 1 byte early", "w[at + (128 + j)]", "w[at + (127 + j)]"),
 "b04": ("q6: scales from 1 byte early", "w[at + (192 + k)]", "w[at + (191 + k)]"),
 "b05": ("q6: the last scale isn't read", "while k < 16 {\n        scales[k] = signed", "while k < 15 {\n        scales[k] = signed"),
 "b06": ("q6: scales from 128 on taken as 255 - v", "(v as i32 - 256) as i8", "(255 - v as i32) as i8"),
 "b07": ("q6: the last block isn't read, so scratch is stale", "while b < blocks.len() {\n        blocks[b] = load_block_q6", "while b + 1 < blocks.len() {\n        blocks[b] = load_block_q6"),
 "b08": ("q6: block index off by one, around the end", "load_block_q6(w, b * 210)", "load_block_q6(w, (b + 1) % blocks.len() * 210)"),
 "b09": ("q6: blocks 208 bytes apart", "load_block_q6(w, b * 210)", "load_block_q6(w, b * 208)"),
 "b10": ("q6: x isn't quantized, so scratch is stale", "    quantize_row(x, quants);\n    vec_dot_q6", "    vec_dot_q6"),
 "b11": ("q6: bsums zeroed after quantizing", "    quantize_row(x, quants);\n    vec_dot_q6", "    quantize_row(x, quants);\n" + ZERO + "    vec_dot_q6"),
 "b12": ("q6: 1% too large", "vec_dot_q6(weights, quants)\n}", "1.01 * vec_dot_q6(weights, quants)\n}"),
 "a17": ("q4: 1 part in 100,000 too large", "vec_dot_q4(weights, quants)\n}", "1.00001 * vec_dot_q4(weights, quants)\n}"),
 "b13": ("q6: 1 part in 100,000 too large", "vec_dot_q6(weights, quants)\n}", "1.00001 * vec_dot_q6(weights, quants)\n}"),
 "a18": ("q4: wrong sign when below 2^-16", "    vec_dot_q4(weights, quants)\n}", "    let r = vec_dot_q4(weights, quants);\n    if r.abs() < 0.0000152587890625 { -r } else { r }\n}"),
 "b14": ("q6: wrong sign when below 2^-16", "    vec_dot_q6(weights, quants)\n}", "    let r = vec_dot_q6(weights, quants);\n    if r.abs() < 0.0000152587890625 { -r } else { r }\n}"),
 "h01": ("both: the bytes of a half swapped", "x[at] as u16 + x[at + 1] as u16 * 256", "x[at + 1] as u16 + x[at] as u16 * 256"),
 "h02": ("both: quantizing skips the last block", "while i < y.len() {\n        y[i] = quantize_block", "while i + 1 < y.len() {\n        y[i] = quantize_block"),
 "e01": ("equal in effect: x quantized before the row is read", "    load_row_q4(w, weights);\n    quantize_row(x, quants);\n", "    quantize_row(x, quants);\n    load_row_q4(w, weights);\n"),
}
src = (K / "src/main.rt").read_text(); tsv = K / "mutants/results.tsv"
rows = dict(l.split("\t", 1) for l in tsv.read_text().splitlines()) if tsv.exists() else {}
only_fuzz = "--fuzz" in sys.argv  # keeps the proof column of an earlier run
proving, saving = threading.Lock(), threading.Lock()  # trials share one cache, so one at a time
def one(id):
    what, old, new = M[id]; assert not old or src.count(old) == 1, (id, src.count(old))
    d = OUT / id / NAME; shutil.rmtree(d.parent, ignore_errors=True); (d / "src").mkdir(parents=True)
    for x in ("specs", "proofs"): shutil.copytree(K / x, d / x)
    (d / "src/main.rt").write_text(src.replace(old, new) if old else src)
    if only_fuzz: old_row = rows[id].split("\t"); verdict, said = old_row[1], old_row[-1]
    else:
        with proving: p = subprocess.run([ROOT / "toolchain/rr", "dev", d.parent, NAME], capture_output=True, text=True, env=dict(os.environ, RR_MEM="3g")); log = p.stdout + p.stderr
        (d.parent / "dev.log").write_text(log); errors = [l for l in log.splitlines() if l.startswith("error")]
        names = lambda e: "no field" in e or "can be named from here" in e or "names no" in e
        verdict = "accepted" if p.returncode == 0 else "NO ANSWER" if "] exit 1," not in log else \
            "refused, names only" if errors and all(map(names, errors)) else "refused"
        said = " | ".join(e[:160] for e in errors[:3])
    f = subprocess.run([K / "fuzz/run.sh", "7", "120", d / "src/main.rt"], capture_output=True, text=True, env=dict(os.environ, TAG=f"_{id}"))
    lines = f.stdout.strip().splitlines() or [f.stderr.strip()[-200:]]
    first = next((l for l in lines if "OUTSIDE" in l), "")
    rows[id] = "\t".join([what, verdict, "right" if f.returncode == 0 else "WRONG", first[:200], lines[-1][:240], said])
    shutil.rmtree(ROOT / f"build/mul_row/fuzz_{id}", ignore_errors=True)
    with saving: tsv.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(rows.items())))
    print(id, rows[id], flush=True)
    for x in ("specs", "proofs"): shutil.rmtree(d / x)
with cf.ThreadPoolExecutor(4) as pool: list(pool.map(one, [a for a in sys.argv[1:] if a != "--fuzz"] or M))
