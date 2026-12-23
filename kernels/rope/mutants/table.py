"""mutants/table.py: the README's table from the logs of run.py: each mutant's verdict, why it was refused, and which clauses
its outputs break, by running fuzz/check.py on the outputs that run.py left in build/rope."""
import os, subprocess, sys
sys.dont_write_bytecode = True
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); import run
root = run.root; rows = []
short = {"rotate differs from upstream": "`Computed`", "rotate_in_place differs from upstream": "`Computed`",
  "rope differs from upstream's rotation by its table": "`Computed`", "rope_in_place differs": "`Computed`",
  "table bound": "`TablePair`", "rope bound": "`RopePair`", "rotation bound": "`RotatesNear`", "a table value is above 1": "`IsUnit`"}
for line in open(f"{here}/results.tsv"):
    name, proofs = line.rstrip("\n").split("\t")[:2]
    d = f"{root}/build/rope/fuzz_{name}"
    log = subprocess.run([sys.executable, "-I", f"{run.crate}/fuzz/check.py", "check", f"{d}/in.bin", f"{d}/out.bin", f"{root}/build/rope/upstream.dylib"], capture_output=True, text=True).stdout
    kinds = list(dict.fromkeys(short[k] for k in short if any(l.startswith("FAIL " + k) for l in log.splitlines())))
    dev = open(f"{root}/build/rope/mutants/{name}/dev.log").read()
    where = "-" if proofs == "PROVED" else "names" if "has no field" in dev or "not in scope" in dev else "a goal"
    print(f"| {name} | {proofs} | {where} | {', '.join(kinds) or ('none' if 'ALL CLAUSES HOLD' in log else 'NO ANSWER')} |", flush=True)
