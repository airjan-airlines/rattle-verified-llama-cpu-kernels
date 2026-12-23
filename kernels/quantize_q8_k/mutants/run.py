#!/usr/bin/env python3
"""mutants/run.py [ID]...: for each mutant, tries the proofs (dev, exit 0 = accepted) and fuzzes it against upstream.
Rows go to results.tsv. m00 is the unchanged kernel, the control."""
import pathlib, re, shutil, subprocess, sys
here = pathlib.Path(__file__).resolve().parent; crate = here.parent; root = crate.parent.parent
build = root / "build/quantize_q8_k/mutants"
M = [
 ("m00", "none (control)", "", ""),
 ("m01", "peak: > to <", "v.abs() > max.abs()", "v.abs() < max.abs()"),
 ("m02", "peak: > to >=, so the last of equals", "v.abs() > max.abs()", "v.abs() >= max.abs()"),
 ("m03", "peak: signed comparison", "v.abs() > max.abs()", "v > max"),
 ("m04", "peak: loses the sign", "max = v;", "max = v.abs();"),
 ("m05", "peak: starts at 1", "let mut i = 0;\n    while i < x.len()", "let mut i = 1;\n    while i < x.len()"),
 ("m06", "peak: last float skipped", "while i < x.len()", "while i + 1 < x.len()"),
 ("m07", "scale: wrong sign", "-127.0 / max", "127.0 / max"),
 ("m08", "scale: -128 (upstream's older form)", "-127.0 / max", "-128.0 / max"),
 ("m09", "d: not inverted", "d: 1.0 / iscale", "d: iscale"),
 ("m10", "d: max / -127, one rounding fewer", "d: 1.0 / iscale", "d: max / -127.0"),
 ("m11", "rounds toward zero", ".round_ties_even()", ".trunc()"),
 ("m12", "rounds ties away from zero", ".round_ties_even()", ".round()"),
 ("m13", "quants: last one dropped", "while i < 256", "while i < 255"),
 ("m14", "quants: index off by one", "qs[i] = quantize(iscale, x[i]);", "qs[i] = quantize(iscale, x[(i + 1) % 256]);"),
 ("m15", "quants: divides", "(iscale * v)", "(v / iscale)"),
 ("m16", "sums: - for +", "sum += qs", "sum -= qs"),
 ("m17", "sums: last addend skipped", "while k < 16", "while k < 15"),
 ("m18", "sums: wrong stride", "qs[16 * j + k]", "qs[15 * j + k]"),
 ("m19", "sums: starts at 1", "let mut sum = 0i16", "let mut sum = 1i16"),
 ("m20", "sums: last group dropped", "while j < 16", "while j < 15"),
 ("m21", "tiny test: <= to <", "max.abs() <= f32", "max.abs() < f32"),
 ("m22", "tiny test: only zeros, as upstream", "f32::from_bits(0x02fe0000)", "0.0"),
 ("m23", "tiny test: one float too many", "0x02fe0000", "0x02fe0001"),
 ("m24", "zeros: d = 1", "BlockQ8K { d: 0.0, qs: [0; 256], bsums: [0; 16] };\n    }\n    let iscale", "BlockQ8K { d: 1.0, qs: [0; 256], bsums: [0; 16] };\n    }\n    let iscale"),
 ("m25", "always returns zeros", "if max.abs() <= f32::from_bits(0x02fe0000) {", "if max.abs() >= 0.0 {"),
 ("m26", "row: first block skipped", "let mut i = 0;\n    while i < y.len()", "let mut i = 1;\n    while i < y.len()"),
 ("m27", "row: always the first floats", "&x[256 * i..256 * i + 256]", "&x[0..256]"),
 ("m28", "row: last block dropped", "while i < y.len()", "while i + 1 < y.len()"),
 ("m29", "v * iscale (equivalent)", "(iscale * v)", "(v * iscale)"),
 ("m30", "sums from the end (equivalent)", "qs[16 * j + k]", "qs[16 * j + (15 - k)]"),
]
want = sys.argv[1:]
rows = {}
tsv = here / "results.tsv"
if tsv.exists():
    for l in tsv.read_text().splitlines()[1:]: rows[l.split("\t")[0]] = l
text = (crate / "src/main.rt").read_text()
for id, what, old, new in M:
    if want and id not in want: continue
    assert not old or text.count(old) == 1, (id, text.count(old))
    d = build / id / "quantize_q8_k"; shutil.rmtree(d.parent, ignore_errors=True); d.mkdir(parents=True)
    for f in ("specs", "proofs", "src"): shutil.copytree(crate / f, d / f)
    (d / "src/main.rt").write_text(text.replace(old, new) if old else text)
    import os
    p = subprocess.run([root / "toolchain/rr", "dev", d.parent, "quantize_q8_k"], capture_output=True, text=True, env={**os.environ, "RR_MEM": "3g"})
    log = p.stdout + p.stderr; (d.parent / "dev.log").write_text(log)
    # A proof about the mutant fails where its goal is written in Lib.antt, or as an open goal of a function.
    goals = re.findall(r"^    goal ([\w-]+)", log, re.M); lib = (crate / "proofs/Lib.antt").read_text().splitlines()
    for n in re.findall(r"proofs/Lib\.antt:(\d+)", log):
        for k in range(int(n) - 1, -1, -1):
            m = re.match(r"(?:pub )?([\w-]+)[ {].*:", lib[k])
            if m and not lib[k].startswith(" "): goals.append(m[1]); break
    f = subprocess.run([crate / "fuzz/run.sh", "1", "4000", d / "src/main.rt"], capture_output=True, text=True, env={**os.environ, "TAG": "-mutant"})
    out = f.stdout + f.stderr; (d.parent / "fuzz.log").write_text(out)
    diff = re.search(r"differences from upstream: (\d+)", out); broken = re.search(r"spec broken: (\d+)", out)
    fuzz = f"{diff[1]} blocks differ, {broken[1]} bounds broken" if diff else "no result: " + (out.strip().splitlines() or ["?"])[-1][:80]
    verdict = "ACCEPTED" if p.returncode == 0 else f"refused (exit {p.returncode})"
    rows[id] = "\t".join([id, what, verdict, ", ".join(dict.fromkeys(goals))[:160], fuzz]); print(rows[id], flush=True)
    tsv.write_text("id\tmutation\tproof\tfirst goals that fail\tfuzz, seed 1, 9962 blocks\n" + "\n".join(rows[k] for k in sorted(rows)) + "\n")
