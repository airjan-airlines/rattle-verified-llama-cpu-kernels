#!/usr/bin/env python3
"""mutants/run.py [ID...]: for each mutant of src/main.rt, tries the unchanged specs and proofs (`rr dev`, exit 0 = accepted),
and fuzzes it against the oracle and exact arithmetic. Rows go to mutants/results.tsv, crates to build/. c00 is the control.
Kinds of refusal: "goal" if the prover judged a goal or a term's type, "names" if a proof only cites a name that is gone."""
import os, pathlib, shutil, subprocess, sys
K = pathlib.Path(__file__).resolve().parent.parent; NAME = K.name; ROOT = K.parent.parent; OUT = ROOT / "build" / NAME / "mutants"
M = {
 "c00": ("control, no change", "", ""),
 "m01": ("low nibble always", "{ lows >> 4 }", "{ lows & 15 }"),
 "m02": ("nibbles swapped", "i % 128 < 64", "i % 128 >= 64"),
 "m03": ("low mask 7", "lows & 15", "lows & 7"),
 "m04": ("low shift 3", "lows >> 4", "lows >> 3"),
 "m05": ("2-bit shift 3 for run 1", "(highs >> 2) & 3", "(highs >> 3) & 3"),
 "m06": ("2-bit shifts of runs 1 and 2 swapped", "1 => (highs >> 2) & 3,\n        2 => (highs >> 4) & 3,", "1 => (highs >> 4) & 3,\n        2 => (highs >> 2) & 3,"),
 "m07": ("2-bit mask 1", "0 => highs & 3", "0 => highs & 1"),
 "m08": ("high bits joined at bit 3", "(high << 4)", "(high << 3)"),
 "m09": ("low byte off by one", "ql[i / 128 * 64 + i % 64]", "ql[i / 128 * 64 + (i + 1) % 64]"),
 "m10": ("high byte off by one", "qh[i / 128 * 32 + i % 32]", "qh[i / 128 * 32 + (i + 1) % 32]"),
 "m11": ("missing - 32", "as i32 - 32", "as i32"),
 "m12": ("- 31", "as i32 - 32", "as i32 - 31"),
 "m13": ("scale index off by one", "scales[i / 16]", "scales[(i / 16 + 1) % 16]"),
 "m14": ("unsigned scale", "scales[i / 16] as i32", "u8::from_le_bytes(scales[i / 16].to_le_bytes()) as i32"),
 "m15": ("unsigned activation", "(q8[i] as i32", "(u8::from_le_bytes(q8[i].to_le_bytes()) as i32"),
 "m16": ("activation index off by one", "(q8[i] as", "(q8[(i + 1) % 256] as"),
 "m17": ("last product dropped", "while i < 256 {", "while i < 255 {"),
 "m18": ("last block skipped", "while i < x.len() {", "while i + 1 < x.len() {"),
 "m19": ("first block skipped", "    let mut i = 0usize;\n    while i < x.len()", "    let mut i = 1usize;\n    while i < x.len()"),
 "m20": ("each block against the first activations", "&y[i]", "&y[0]"),
 "m21": ("sums not accumulated", "sums += product", "sums = product"),
 "m22": ("subtracted", "sums += product", "sums -= product"),
 "m23": ("returns zero", "    sums\n}", "    0.0\n}"),
 "m24": ("d dropped", "d * dy * nearest(s)", "dy * nearest(s)"),
 "m25": ("an error of 2^-20", "    sums\n}", "    sums * 1.00000095367431640625\n}"),
 "m26": ("wrong at one input: a sum of -2^27 gives 0", "    sum\n}", "    if sum == -134217728 { 0 } else { sum }\n}"),
 "e01": ("`+` and `*` for `|` and `<<`", "low | (high << 4)", "low + high * 16"),
 "e02": ("d * (dy * s) for (d * dy) * s", "d * dy * nearest(s)", "d * (dy * nearest(s))"),
}
src = (K / "src/main.rt").read_text(); tsv = K / "mutants/results.tsv"
rows = dict(l.split("\t", 1) for l in tsv.read_text().splitlines()) if tsv.exists() else {}
for id in sys.argv[1:] or M:
    what, old, new = M[id]; assert not old or src.count(old) == 1, (id, src.count(old))
    d = OUT / id / NAME; shutil.rmtree(d.parent, ignore_errors=True); (d / "src").mkdir(parents=True)
    for x in ("specs", "proofs"): shutil.copytree(K / x, d / x)
    (d / "src/main.rt").write_text(src.replace(old, new) if old else src)
    p = subprocess.run([ROOT / "toolchain/rr", "dev", d.parent, NAME], capture_output=True, text=True); log = p.stdout + p.stderr
    (d.parent / "dev.log").write_text(log); errors = [l for l in log.splitlines() if l.startswith(("error", "    goal"))]
    verdict = "accepted" if p.returncode == 0 else "NO ANSWER" if "] exit 1," not in log else \
        "refused, names" if errors and all(("no field" in e or "can be named from here" in e) for e in errors) else "refused, goal"
    f = subprocess.run([K / "fuzz/run.sh", "7", "400", d / "src/main.rt"], capture_output=True, text=True, env=dict(os.environ, TAG="_mutant"))
    last = (f.stdout.strip().splitlines() or [f.stderr.strip()[-200:]])[-1]
    rows[id] = "\t".join([what, verdict, "fuzz passes" if f.returncode == 0 else "fuzz FAILS", last[:170], (errors[0] if errors else "")[:200]])
    tsv.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(rows.items()))); print(id, rows[id], flush=True)
