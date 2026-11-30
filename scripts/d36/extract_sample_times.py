"""Measure per-protein proteina sampling seconds from the D36f pipeline log.

The pipeline emits timestamped
    [GPU n] Starting processing for <PID>
    [GPU n] Proteina inference completed for <PID>
so sample_sec is the difference. ⛔ The FIRST protein handled by each GPU worker carries
the ~1500 s torch.compile, which is amortised over the rest of the run -- exactly the
contamination that made 8XHT_A a 9043 s "outlier" in the locked table, where the
derivation then fell back to the length fit for it. Those rows are emitted with
compile_contaminated=1 so derive_N_16.py does the same rather than inflating their N.
"""
import argparse
import csv
import glob
import os
import re
from datetime import datetime

ap = argparse.ArgumentParser()
ap.add_argument("--logs", nargs="+", required=True)
ap.add_argument("--eval_csv", default=os.path.expanduser("~/d36/eval_bad_afdb_relaxed42.csv"))
ap.add_argument("--out", default=os.path.expanduser("~/d36/d36f_sample_times.csv"))
args = ap.parse_args()
csv.field_size_limit(10_000_000)

ev = {r["pdb"]: r for r in csv.DictReader(open(args.eval_csv))}
TS = r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),(\d{3}) - \w+ - \[GPU (\d+)\] "
START = re.compile(TS + r"Starting processing for (\S+)")
DONE = re.compile(TS + r"Proteina inference completed for (\S+)")


def t(m):
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp() + int(m.group(2)) / 1000


started, rows, first_on_gpu = {}, [], {}
for path in sorted(p for g in args.logs for p in glob.glob(g)):
    for ln in open(path, errors="replace"):
        m = START.match(ln)
        if m:
            started[(m.group(3), m.group(4))] = t(m)
            continue
        m = DONE.match(ln)
        if not m:
            continue
        gpu, pid = m.group(3), m.group(4)
        t0 = started.get((gpu, pid))
        if t0 is None:
            print(f"  WARN {pid}: completion with no matching start on GPU {gpu} -- skipped")
            continue
        contaminated = int(gpu not in first_on_gpu)
        first_on_gpu.setdefault(gpu, pid)
        rows.append({"pid": pid, "length": ev[pid]["struct_seqlen"],
                     "sample_sec": round(t(m) - t0), "gpu": gpu,
                     "compile_contaminated": contaminated})

rows.sort(key=lambda r: int(r["length"]))
print(f"{'pid':<9} {'L':>4} {'sample_sec':>11} {'gpu':>4}  note")
for r in rows:
    note = "FIRST on this GPU -> compile-contaminated, will use fit" if r["compile_contaminated"] else ""
    print(f"{r['pid']:<9} {r['length']:>4} {r['sample_sec']:>11} {r['gpu']:>4}  {note}")

with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["pid", "length", "sample_sec", "gpu",
                                       "compile_contaminated"])
    w.writeheader()
    w.writerows(rows)
usable = sum(1 for r in rows if not r["compile_contaminated"])
print(f"\nwrote {args.out}: {len(rows)} proteins, {usable} usable measurements, "
      f"{len(rows)-usable} compile-contaminated")
