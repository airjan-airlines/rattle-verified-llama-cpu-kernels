#!/usr/bin/env python3
"""mutants/run.py [ID]...: for each mutant of src/main.rt, the prover's trial with specs and proofs unchanged (exit 0 =
accepted), and the fuzzer. Crates go to mutants/ID/, rows to mutants/results.tsv. c00 is the control."""
import pathlib, re, shutil, subprocess, sys, concurrent.futures as cf
K = pathlib.Path(__file__).resolve().parent.parent; NAME = K.name; ROOT = K.parent.parent; OUT = ROOT / "build" / NAME
M = [  # id, what, old, new
 ("c00", "control, no change", "", ""),
 ("m01", "nibbles swapped", "j % 2 == 0", "j % 2 == 1"),
 ("m02", "low nibble always", "two >> 4 }", "two & 15 }"),
 ("m03", "quant mask 7", "two & 15 }", "two & 7 }"),
 ("m04", "quant shift 3", "two >> 4 }", "two >> 3 }"),
 ("m05", "scale mask 31", "(x[q + j] & 63,", "(x[q + j] & 31,"),
 ("m06", "min mask 127", "x[q + (j + 4)] & 63)", "x[q + (j + 4)] & 127)"),
 ("m07", "high bits of the scale shifted by 5", "(x[q + (j - 4)] >> 6)", "(x[q + (j - 4)] >> 5)"),
 ("m08", "high bits of the scale dropped", "((low & 15) | ((x[q + (j - 4)] >> 6) << 4),", "(low & 15,"),
 ("m09", "high bits of scale and min swapped", "(low & 15) | ((x[q + (j - 4)] >> 6) << 4), (low >> 4) | ((x[q + j] >> 6) << 4)", "(low & 15) | ((x[q + j] >> 6) << 4), (low >> 4) | ((x[q + (j - 4)] >> 6) << 4)"),
 ("m10", "scale index off by one", "get_scale_min_k4(x, at, j)", "get_scale_min_k4(x, at, (j + 1) % 8)"),
 ("m11", "scale and min swapped", "let (sc, m) =", "let (m, sc) ="),
 ("m12", "min added", "q as f32 - m1", "q as f32 + m1"),
 ("m13", "min skipped", "q as f32 - m1", "q as f32"),
 ("m14", "sign of the whole", "d1 * q as f32 - m1", "m1 - d1 * q as f32"),
 ("m15", "returns zero", "d1 * q as f32 - m1", "0.0"),
 ("m16", "last block dropped", "let nb = y.len() / 256;", "let nb = (y.len() / 256).saturating_sub(1);"),
 ("m17", "last number of a run dropped", "while l < 32 {", "while l < 31 {"),
 ("m18", "last run dropped", "while j < 8 {", "while j < 7 {"),
 ("m19", "byte off by one", "j / 2 * 32 + l]", "j / 2 * 32 + (l + 1) % 32]"),
 ("m20", "quants read 32 bytes off in the second half", "x[at + 16 + j / 2 * 32 + l]", "x[at + 16 + j % 4 * 32 + l]"),
 ("m21", "d and dmin swapped", "let d = f16_to_f32(load_half(x, at));\n        let min = f16_to_f32(load_half(x, at + 2));", "let min = f16_to_f32(load_half(x, at));\n        let d = f16_to_f32(load_half(x, at + 2));"),
 ("m22", "every block reads the first", "let at = b * 144;", "let at = b * 0;"),
 ("m23", "halves with the high byte first", "x[at] as u16 + x[at + 1] as u16 * 256", "x[at + 1] as u16 + x[at] as u16 * 256"),
 ("m24", "a second rounding: m1 times 1 + 2^-23", "let m1 = min * m as f32;", "let m1 = min * m as f32 * 1.00000012;"),
 ("m25", "one input wrong: quant 15 of scale 63 as 14", "= d1 * q as f32 - m1", "= d1 * (if q == 15 && sc == 63 { 14u8 } else { q }) as f32 - m1"),
 ("m26", "output index off by one", "y[b * 256 + j * 32 + l]", "y[b * 256 + j * 32 + (l + 1) % 32]"),
 ("e01", "a fused multiply and subtract", "d1 * q as f32 - m1", "d1.mul_add(q as f32, -m1)"),
 ("e02", "d * (sc * q) for (d * sc) * q", "d1 * q as f32", "d * (sc as u32 * q as u32) as f32"),
 ("e03", "`+` and `*` for `|` and `<<` in the scales", "((low & 15) | ((x[q + (j - 4)] >> 6) << 4),", "((low & 15) + (x[q + (j - 4)] >> 6) * 16,"),
 ("e04", "+0 for each zero", "d1 * q as f32 - m1", "d1 * q as f32 - m1 + 0.0"),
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
with cf.ThreadPoolExecutor(2) as pool:
    for id, row in pool.map(one, [m for m in M if not want or m[0] in want]):
        rows[id] = row; tsv.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(rows.items()))); print(id, row, flush=True)
