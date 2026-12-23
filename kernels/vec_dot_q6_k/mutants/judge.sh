#!/bin/bash
# mutants/judge.sh: two verdicts of `--proved` beside the trials of run.py.
# broken: the mutant m11 (missing - 32) with the unchanged proofs, which must be refused.
# e02: d * (dy * s), whose own proof is reordered.antt, with the unchanged specs, which must pass.
set -uo pipefail
k=$(cd "$(dirname "$0")/.." && pwd); root=$(cd "$k/../.." && pwd); b=$root/build/vec_dot_q6_k/judge; rm -rf "$b"; mkdir -p "$b/out"
for n in broken e02; do mkdir -p "$b/$n/vec_dot_q6_k"; cp -R "$k"/{src,specs,proofs} "$b/$n/vec_dot_q6_k/"; done
sed -i '' 's/ as i32 - 32;/ as i32;/' "$b/broken/vec_dot_q6_k/src/main.rt"
sed -i '' 's/d \* dy \* nearest(s)/d * (dy * nearest(s))/' "$b/e02/vec_dot_q6_k/src/main.rt"
cat "$k/mutants/reordered.antt" >> "$b/e02/vec_dot_q6_k/proofs/Real.antt"
python3 - "$b/e02/vec_dot_q6_k/proofs/Lib.antt" <<'E'
import sys
p = sys.argv[1]; t = open(p).read()
i = t.index("whole : (d dy : Float)"); j = t.index("-- ---- The loop over blocks")
one = "known.args.d known.args.dy known.args.s"; f = "known.nearest.result known.nearest.ensures.value"
t = t[:i] + f'''again : (d dy : Float) (s : ℤ) (f : Float) → f ≡ nearest s → Reordered d dy s
    → IsFinite (mul binary32 dy f) × IsProduct d dy s (mul binary32 d (mul binary32 dy f))
again d dy s f is it =
    subst (λ g. IsFinite (mul binary32 dy g) × IsProduct d dy s (mul binary32 d (mul binary32 dy g))) (sym is) (it.first, it.all)

pub product-not_nan_mul-result {{𝓁}} : product-not_nan_mul-result-goal {{𝓁}}
product-not_nan_mul-result known =
    let (d, dy, s) = known.requires in number (not_nan _ (again {one} {f} (reordered_is {one} d dy s)).0)

pub product-not_nan_mul-result-2 {{𝓁}} : product-not_nan_mul-result-2-goal {{𝓁}}
product-not_nan_mul-result-2 known =
    let (d, dy, s) = known.requires in number (not_nan _ (again {one} {f} (reordered_is {one} d dy s)).1.0)

pub product-returns {{𝓁}} : product-returns-goal {{𝓁}}
product-returns known = let (d, dy, s) = known.requires in (again {one} {f} (reordered_is {one} d dy s)).1

''' + t[j:]
t = t.replace("Real use product_is", "Real use Reordered, reordered_is").replace("from RattleIeee.Arithmetic use mul", "from RattleFloats.Value use IsFinite\nfrom RattleIeee.Arithmetic use mul")
open(p, "w").write(t)
E
for n in broken e02; do OUT=$b/out "$root/toolchain/rr" "$n" "$b/$n" --proved --build-only -o "/out/$n" vec_dot_q6_k > "$b/$n.log" 2>&1; echo "$n: exit $?"; done
