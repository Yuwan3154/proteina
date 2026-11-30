"""W17 artifact guard for d36_s4_ours.sbatch outputs (reads each <pid>.tar, never a job exit code).

Per protein: sample PDB count == --nsamp, ProteinEBM CSV rows == --nsamp with finite energy and tm_ref_template,
AF2Rank rc6 CSVs for model_1 and model_2 with --topk rows each, and the D36aq C8 step-5 evidence
(af2rank_summary json + gdt_* columns + finite tm_ref_pred / tm_template_pred, scorer vs step-5 tm_ref_pred).
status: OK | AF2RANK_MISSING (sampling + EBM complete, AF2Rank CSV absent -> QFD=1 resubmit candidate) | INCOMPLETE.
Usage: w17_s4_check.py --ib <inference/<config>/seq_cond_segment> --nsamp 1024 --out <csv> PID [PID ...]
Exit 1 unless every protein is OK.
"""
import argparse
import csv
import io
import math
import os
import re
import sys
import tarfile

import pandas as pd

V = "af2rank_uniform_rc6"
MODELS = [("m1", "af2rank_analysis"), ("m2", "af2rank_analysis_model_2_ptm")]

ap = argparse.ArgumentParser()
ap.add_argument("--ib", required=True)
ap.add_argument("--nsamp", type=int, required=True)
ap.add_argument("--topk", type=int, default=5)
ap.add_argument("--out", required=True)
ap.add_argument("pids", nargs="+")
args = ap.parse_args()


def finite(s):
    return s.notna() & s.map(lambda x: math.isfinite(float(x)) if pd.notna(x) else False)


rows, worst = [], 0.0
for pid in args.pids:
    r = {"pid": pid, "tar": 0, "n_samples": 0, "ebm_rows": 0, "ebm_finite": 0, "m1_rows": 0, "m2_rows": 0,
         "step5": 0, "max_d_step5": "", "status": "INCOMPLETE", "note": ""}
    tp = os.path.join(args.ib, pid + ".tar")
    if not os.path.exists(tp):
        r["note"] = "no tar"
        rows.append(r)
        continue
    r["tar"] = 1
    with tarfile.open(tp) as t:
        mem = {m.name: m for m in t.getmembers() if m.isfile()}
        rd = lambda n: t.extractfile(mem[n]).read()
        samp = re.compile(rf"^{re.escape(pid)}/[^/]+\.pdb$")
        r["n_samples"] = sum(1 for n in mem if samp.match(n))
        ebm = [n for n in mem if n.endswith(f"/proteinebm_scores_{pid}.csv")]
        if len(ebm) == 1:
            e = pd.read_csv(io.BytesIO(rd(ebm[0])))
            r["ebm_rows"] = len(e)
            r["ebm_finite"] = int((finite(e["energy"]) & finite(e["tm_ref_template"])).sum()) if "tm_ref_template" in e else 0
        else:
            r["note"] += f"ebm csv count {len(ebm)}; "
        tk = f"{pid}/{V}/af2rank_topk_summary_{pid}.csv"
        topk = pd.read_csv(io.BytesIO(rd(tk))).set_index("template_file") if tk in mem else None
        ok5 = topk is not None
        for m, sub in MODELS:
            c, js = f"{pid}/{V}/{sub}/af2rank_scores_{pid}.csv", f"{pid}/{V}/{sub}/af2rank_summary_{pid}.json"
            if c not in mem:
                ok5 = False
                continue
            df = pd.read_csv(io.BytesIO(rd(c)))
            r[f"{m}_rows"] = len(df)
            miss = [k for k in ("gdt_ref_template", "gdt_ref_pred", "gdt_template_pred") if k not in df.columns]
            if js not in mem or miss or len(df) == 0 or not finite(df["tm_ref_pred"]).all() \
                    or not finite(df["tm_template_pred"]).all() or topk is None:
                ok5 = False
                r["note"] += f"{m} step-5 evidence missing (json={js in mem}, cols {miss}); "
                continue
            for _, x in df.iterrows():
                d = abs(float(x["tm_ref_pred"]) - float(topk.loc[x["structure_file"], f"{m}_tm_ref_pred"]))
                worst = max(worst, d)
                r["max_d_step5"] = round(max(d, float(r["max_d_step5"] or 0)), 4)
        r["step5"] = int(ok5)
    full = r["n_samples"] == args.nsamp and r["ebm_rows"] == args.nsamp and r["ebm_finite"] == args.nsamp
    af2 = r["m1_rows"] == args.topk and r["m2_rows"] == args.topk and r["step5"]
    if full and af2:
        r["status"] = "OK"
    elif full and r["m1_rows"] == 0 and r["m2_rows"] == 0:
        r["status"] = "AF2RANK_MISSING"
    rows.append(r)

with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for r in rows:
    print("S4CHECK", " ".join(f"{k}={v}" for k, v in r.items()))
n_ok = sum(r["status"] == "OK" for r in rows)
print(f"S4CHECK_STEP5_MAX_ABS_D {worst:.4f}")
print(f"S4CHECK {'PASS' if n_ok == len(rows) else 'FAIL'} {n_ok}/{len(rows)} OK; "
      f"AF2RANK_MISSING={[r['pid'] for r in rows if r['status'] == 'AF2RANK_MISSING']} "
      f"INCOMPLETE={[r['pid'] for r in rows if r['status'] == 'INCOMPLETE']} -> {args.out}")
sys.exit(0 if n_ok == len(rows) else 1)
