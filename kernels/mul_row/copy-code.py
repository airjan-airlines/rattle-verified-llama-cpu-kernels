"""copy-code.py KERNELS MAIN.RT [--check]: puts the functions of the finished kernels above the marker line of MAIN.RT, with
only the renamings below. What stands under the marker is this crate's own. With --check it only compares."""
import re, sys
k, out = sys.argv[1:3]; check = "--check" in sys.argv; MARK = "// ======== The composition ========\n"
def src(n): return open(f"{k}/{n}/src/main.rt").read()
def item(t, head):  # an item with the comments and attributes above it
    i = t.index(head); j = t.index("\n}\n", i) + 3; lines = t[:i].split("\n")[:-1]; n = len(lines)
    while n and lines[n-1].startswith(("///", "#[")): n -= 1
    return "\n".join(lines[n:]) + "\n" + t[i:j]
def specs(t, m): return re.sub(r"\bspecs\.", f"specs.{m}.", t)
def fns(t, names): return re.sub(r"\b(%s)\(" % "|".join(names), lambda m: names[m[1]] + "(", t)
q8, d4, d6, f4 = map(src, ("quantize_q8_k", "vec_dot_q4_k", "vec_dot_q6_k", "dequantize_q4_k"))
copy = lambda t: t.replace("#[derive(Drop)]", "#[derive(Copy, Clone)]")
parts = ["#![targets(\"x86_64-linux\")]\n\n// Above the marker, this text is written by copy-code.py from the finished kernels.\n\nuse std::simd::Simd;\n\n"
         "ghost { from native.List use get_or };\nghost { from RattleFloats.Value use IsFinite, val };\n"]
parts += [item(f4, "pub fn f16_to_f32("), item(f4, "pub fn load_half(")]
parts += [specs(item(q8, h), "quantize") for h in ("pub struct BlockQ8K", "fn peak(", "fn quantize(", "fn quantize_all(", "fn sums(", "pub fn quantize_block(", "pub fn quantize_row(")]
n4 = {f: f + "_q4" for f in ("vec_dot", "product", "quants_sum", "mins_sum")}
parts += [copy(item(d4, "pub struct BlockQ4K"))]
parts += [specs(fns(item(d4, f"pub fn {h}("), n4), "dot4") for h in ("unpack_quants", "unpack_scales", "mins_sum", "quants_sum", "nearest", "product", "vec_dot")]
n6 = {f: f + "_q6" for f in ("vec_dot", "product", "quants_sum", "unpack")}
parts += [copy(item(d6, "pub struct BlockQ6K"))]
parts += [specs(fns(item(d6, f"pub fn {h}("), n6), "dot6") for h in ("unpack", "quants_sum", "product", "vec_dot")]
new = "\n".join(parts) + "\n" + MARK
try: old = open(out).read()
except FileNotFoundError: old = MARK
top, own = old.split(MARK)
if check: print("the code is the same" if top + MARK == new else "differs: src/main.rt")
else: open(out, "w").write(new + own)
