"""exports.py: rewrites the end of proofs/Lib.antt, which passes on the answers to goals from each Goals file."""
import os, re
p = os.path.dirname(os.path.abspath(__file__)) + "/proofs/"; t = open(p + "Lib.antt").read(); mark = "-- The answers to the goals, by exports.py\n"
t = t.split(mark)[0].split("pub from Rattle.mul_row.crate.proofs.HalfGoal")[0] + mark
for m in ("HalfGoal", "Q8.Goals", "D4.Goals", "D6.Goals", "GlueGoals"):
    names = re.findall(r"^pub ([^ ]+) \{", open(p + m.replace(".", "/") + ".antt").read(), re.M)
    t += f"pub from Rattle.mul_row.crate.proofs.{m} use\n    " + ",\n    ".join(names) + "\n"
open(p + "Lib.antt", "w").write(t)
