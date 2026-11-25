"""Per-page GriTS-Con of two runs on the pages where their outputs differ.
usage: python out/rot/perpage.py RUN_A RUN_B RESCORER_FROM [--dev-only] [filter]"""
import os, pickle, subprocess, sys, tempfile, re
a, b, ref = sys.argv[1:4]
dev = "--dev-only" if "--dev-only" in sys.argv else ""
flt = [x for x in sys.argv[4:] if x != "--dev-only"]
A = {(r["pdf"], r["page"]): r for r in pickle.load(open(a + "/raw.pkl", "rb"))["results"]}
B = {(r["pdf"], r["page"]): r for r in pickle.load(open(b + "/raw.pkl", "rb"))["results"]}
da, db = pickle.load(open(a + "/raw.pkl", "rb")), pickle.load(open(b + "/raw.pkl", "rb"))
tmp = tempfile.mkdtemp()
def score(d, k, tag):
    dd = dict(d); dd["results"] = [r for r in d["results"] if (r["pdf"], r["page"]) == k]
    o = os.path.join(tmp, tag); os.makedirs(o, exist_ok=True)
    pickle.dump(dd, open(o + "/raw.pkl", "wb"))
    out = subprocess.run([sys.executable, "bench/run_structure.py", "score", o, "--dev-groups", "data/dev_groups.json",
                          "--rescorer-from", ref, "--workers", "1"] + ([dev] if dev else []),
                         capture_output=True, text=True, env=dict(os.environ, PYTHONIOENCODING="utf-8")).stdout
    m = re.findall(r"\| (\w+) \| hybrid \| \d+ \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)", out.split("dev pages left out")[-1])
    return float(m[-1][3]) if m else 0.0
tot = 0.0
for k in A:
    if flt and not any(f in k[0] for f in flt):
        continue
    if A[k]["html"]["align_nn"] != B[k]["html"]["align_nn"] or [x[0] for x in A[k]["pred"]["align_nn"]] != [x[0] for x in B[k]["pred"]["align_nn"]]:
        sa, sb = score(da, k, "a"), score(db, k, "b")
        tot += sb - sa
        print(f"{os.path.basename(k[0])[:50]:50s} p{k[1]:<4} {sa:.3f} -> {sb:.3f}", flush=True)
print("sum of changes", round(tot, 3))
