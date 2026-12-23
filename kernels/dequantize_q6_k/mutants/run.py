#!/usr/bin/env python3
"""mutants/run.py [ID]...: for each mutant of src/main.rt, the prover's trial with specs and proofs unchanged (exit 0 =
accepted), and the fuzzer. Crates go to mutants/ID/, rows to mutants/results.tsv. c00 is the control."""
import os, pathlib, re, shutil, subprocess, sys, concurrent.futures as cf
K = pathlib.Path(__file__).resolve().parent.parent; NAME = K.name; ROOT = K.parent.parent; OUT = ROOT / "build" / NAME
M = [  # id, what, old, new
 ("c00", "control, no change", "", ""),
 ("m01", "nibbles swapped", "j % 4 < 2", "j % 4 >= 2"),
 ("m02", "low nibble always", "{ lows >> 4 }", "{ lows & 15 }"),
 ("m03", "low mask 7", "lows & 15", "lows & 7"),
 ("m04", "low shift 3", "lows >> 4", "lows >> 3"),
 ("m05", "high shift 3 for run 1", "(highs >> 2) & 3", "(highs >> 3) & 3"),
 ("m06", "high shifts of runs 1 and 2 swapped", "1 => (highs >> 2) & 3,\n        2 => (highs >> 4) & 3,", "1 => (highs >> 4) & 3,\n        2 => (highs >> 2) & 3,"),
 ("m07", "high mask 1", "highs & 3,\n", "highs & 1,\n"),
 ("m08", "high bits dropped", "low | (high << 4)", "low"),
 ("m09", "high bits shifted by 3", "low | (high << 4)", "low | (high << 3)"),
 ("m10", "missing - 32", "as i32 - 32", "as i32"),
 ("m11", "- 31", "as i32 - 32", "as i32 - 31"),
 ("m12", "scale index off by one", "j * 2 + l / 16", "(j * 2 + l / 16 + 1) % 16"),
 ("m13", "one scale for 32 numbers", "j * 2 + l / 16", "j * 2"),
 ("m14", "scale read as unsigned", "{ v as i32 - 256 }", "{ v as i32 }"),
 ("m15", "scale's sign dropped", "{ v as i32 - 256 }", "{ 256 - v as i32 }"),
 ("m16", "scale skipped", "d * sc as f32 * q as f32", "d * q as f32"),
 ("m17", "returns zero", "d * sc as f32 * q as f32", "0.0"),
 ("m18", "product negated", "d * sc as f32 * q as f32", "-(d * sc as f32 * q as f32)"),
 ("m19", "last block dropped", "let nb = y.len() / 256;", "let nb = (y.len() / 256).saturating_sub(1);"),
 ("m20", "last number of a run dropped", "while l < 32 {", "while l < 31 {"),
 ("m21", "last run dropped", "while j < 8 {", "while j < 7 {"),
 ("m22", "low byte off by one", "j % 2 * 32 + l)", "j % 2 * 32 + (l + 1) % 32)"),
 ("m23", "high byte off by one", "j / 4 * 32 + l)", "j / 4 * 32 + (l + 1) % 32)"),
 ("m24", "every block reads the first", "let at = b * 210;", "let at = b * 0;"),
 ("m25", "one half high byte first", "x[at] as u16 + x[at + 1] as u16 * 256", "x[at + 1] as u16 + x[at] as u16 * 256"),
 ("m26", "one input wrong: scale -128 as -127", "{ v as i32 - 256 }", "if v == 128 { -127 } else { v as i32 - 256 }"),
 ("m27", "output index off by one", "y[b * 256 + j * 32 + l]", "y[b * 256 + j * 32 + (l + 1) % 32]"),
 ("m28", "an error of one unit: times 1 + 2^-23", "d * sc as f32 * q as f32", "d * sc as f32 * q as f32 * 1.00000012"),
 ("e01", "d * (sc * q) for (d * sc) * q", "d * sc as f32 * q as f32", "d * (sc * q) as f32"),
 ("e02", "`+` and `*` for `|` and `<<`", "low | (high << 4)", "low + high * 16"),
 ("e03", "+0 for each zero", "d * sc as f32 * q as f32", "d * sc as f32 * q as f32 + 0.0"),
]
src = (K / "src/main.rt").read_text(); tsv = K / "mutants/results.tsv"
rows = dict(l.split("\t", 1) for l in tsv.read_text().splitlines()) if tsv.exists() else {}
def one(m):
    id, what, old, new = m
    assert not old or src.count(old) == 1, (id, src.count(old))
    d = K / "mutants" / id / NAME; shutil.rmtree(d.parent, ignore_errors=True); (d / "src").mkdir(parents=True)
    for x in ("specs", "proofs"): shutil.copytree(K / x, d / x)
    text = src.replace(old, new) if old else src; (d / "src/main.rt").write_text(text)
    log = OUT / f"mutant-{id}.log"
    with log.open("w") as f: code = subprocess.call([ROOT / "toolchain/rr", id, d.parent, "--proved", "--build-only", "-o", "/tmp/x", NAME], stdout=f, stderr=f)
    said = log.read_text(); goals = re.findall(r"^    goal (\S+?),? ", said, re.M); errors = [l for l in said.splitlines() if l.startswith("error")]
    test = subprocess.run([K / "fuzz/run.sh", "1", d / "src/main.rt", id], capture_output=True, text=True); lines = (test.stdout + test.stderr).strip().splitlines()
    verdict = "accepted" if code == 0 else f"refused ({code})"
    return id, "\t".join([what, verdict, lines[-1][:240] if lines else "no test", lines[0][:200] if len(lines) > 1 else "", " ".join(goals[:3]) or (errors[0][:160] if errors else "")])
want = sys.argv[1:]
with cf.ThreadPoolExecutor(int(os.environ.get("WORKERS", "2"))) as pool:
    for id, row in pool.map(one, [m for m in M if not want or m[0] in want]):
        rows[id] = row; tsv.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(rows.items()))); print(id, row, flush=True)
