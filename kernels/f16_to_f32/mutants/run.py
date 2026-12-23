#!/usr/bin/env python3
"""Makes each mutant from src/main.rt, tries to prove it (rr dev: exit 0 = accepted) and tests it on all halves.
run.py [ID]...   Results go to ROOT/build/f16_to_f32/mutants.tsv. The mutated crates stay in mutants/ID/."""
import pathlib, re, shutil, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parents[3]
K = ROOT / "kernels/f16_to_f32"; OUT = ROOT / "build/f16_to_f32"
NORMAL = "sign + (exponent + 112) * 8388608 + fraction * 8192"
SPECIAL = "sign + 2139095040 + fraction * 8192"
SUB = "fraction as f32 * f32::from_bits(sign + 864026624)"
M = [  # id, what, old, new
 ("c00", "control, no change", "", ""),
 ("m01", "sign dropped, normal arm", NORMAL, NORMAL[7:]),
 ("m02", "sign from `%` in place of `/`", "bits / 32768 * 2147483648", "bits % 32768 / 16384 * 2147483648"),
 ("m03", "exponent bias 113", "exponent + 112", "exponent + 113"),
 ("m04", "fraction shifted by 12, not 13", NORMAL, NORMAL.replace("8192", "4096")),
 ("m05", "exponent mask 15", "bits / 1024 % 32", "bits / 1024 % 16"),
 ("m06", "fraction mask 511", "bits % 1024;", "bits % 512;"),
 ("m07", "returns zero", None, None),
 ("m08", "subnormal scale 2^-25", "864026624", "855638016"),
 ("m09", "special arm at exponent 30", "exponent == 31", "exponent == 30"),
 ("m10", "sign dropped, subnormal arm", SUB, SUB.replace("sign + ", "")),
 ("m11", "subnormals flushed to zero", SUB, "f32::from_bits(sign)"),
 ("m12", "infinity's exponent 254", "2139095040", "2130706432"),
 ("m13", "NaN digits dropped, so a NaN is infinite", SPECIAL, "sign + 2139095040"),
 ("m14", "off-by-one input", "let bits = h as u32;", "let bits = (h as u32 + 1) % 65536;"),
 ("m15", "fraction subtracted", NORMAL, "sign + (exponent + 112) * 8388608 - fraction * 8192"),
 ("m16", "subnormal arm at exponent 1", "exponent != 0", "exponent != 1"),
 ("m17", "infinity's sign dropped", SPECIAL, SPECIAL[7:]),
 ("m18", "one input wrong: 0x3c01 gives 1.0", "let bits = h as u32;", "let bits = if h == 15361 { 15360 } else { h as u32 };"),
 ("e01", "each NaN becomes +0x7fc00000", "f32::from_bits(" + SPECIAL + ")", "if fraction == 0 { f32::from_bits(sign + 2139095040) } else { f32::from_bits(2143289344) }"),
 ("e02", "shifts and masks for `/` and `%`", "bits / 1024 % 32", "(bits >> 10) & 31"),
 ("e03", "factors swapped", SUB, "f32::from_bits(sign + 864026624) * fraction as f32"),
]
src = (K / "src/main.rt").read_text()
want = sys.argv[1:]
tsv = OUT / "mutants.tsv"
rows = dict(l.split("\t", 1) for l in tsv.read_text().splitlines()) if tsv.exists() else {}
for id, what, old, new in M:
    if want and id not in want: continue
    d = K / "mutants" / id / "f16_to_f32"
    shutil.rmtree(d.parent, ignore_errors=True); d.mkdir(parents=True)
    for x in ("specs", "proofs"): shutil.copytree(K / x, d / x)
    if old is None:
        a, b = src.index("    let bits"), src.index("}\n\n#[total]\nfn main"); t = src[:a] + "    f32::from_bits(0)\n" + src[b:]
    else:
        assert not old or src.count(old) == 1, id; t = src.replace(old, new) if old else src
    (d / "src").mkdir(); (d / "src/main.rt").write_text(t)
    log = OUT / f"mutant-{id}.log"
    with log.open("w") as f: code = subprocess.call([ROOT / "toolchain/rr", "dev", d.parent, "f16_to_f32"], stdout=f, stderr=f)
    text = log.read_text(); first = next((l for l in text.splitlines() if l.startswith("error")), "")[:160]
    where = " ".join(re.findall(r"--> /src/f16_to_f32/(\S+)", text)[:3])
    test = subprocess.run([K / "fuzz/run.sh", d, id], capture_output=True, text=True).stdout.strip().splitlines()
    rows[id] = "\t".join([what, "accepted" if code == 0 else f"refused ({code})", test[-1] if test else "no test", test[0] if len(test) > 1 else "", where, first])
    tsv.write_text("".join(f"{k}\t{v}\n" for k, v in sorted(rows.items())))
    print(id, rows[id], flush=True)
