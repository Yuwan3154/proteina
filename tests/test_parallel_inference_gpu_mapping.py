"""Regression test: each parallel_proteina_inference worker must run on exactly its own entry of
the job's CUDA_VISIBLE_DEVICES (bug found 2026-12-01: the GPU was mapped twice and worker 1 fell
back to the integer index "1", i.e. the same device as worker 0 under SLURM UUID lists).

Drives the real path worker_init_proteina -> process_single_protein_wrapper ->
process_single_protein -> run_proteina_inference and records the env handed to the inference.py
subprocess (subprocess.run is stubbed, nothing is executed). Run: python tests/test_parallel_inference_gpu_mapping.py
"""
import os
import subprocess
import sys
import tempfile
import threading
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proteinfoundation.prediction_pipeline import parallel_proteina_inference as ppi

CASES = [
    "0,1",
    "GPU-1b2c3d4e-0000-0000-0000-00000000000a,GPU-1b2c3d4e-0000-0000-0000-00000000000b",
    "GPU-1b2c3d4e-0000-0000-0000-00000000000b,GPU-1b2c3d4e-0000-0000-0000-00000000000a",
    "2,3",
]


def _subprocess_cvd_for_worker(job_cvd, worker_index, num_gpus, out_dir):
    """CUDA_VISIBLE_DEVICES the inference.py subprocess of worker `worker_index` would see,
    for two consecutive proteins on that worker."""
    seen = []
    saved = (os.environ.get("CUDA_VISIBLE_DEVICES"), subprocess.run,
             ppi.generate_protein_output_dir, ppi.create_single_protein_csv)

    def fake_run(cmd, **kw):
        seen.append(kw["env"]["CUDA_VISIBLE_DEVICES"])
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    os.environ["CUDA_VISIBLE_DEVICES"] = job_cvd
    subprocess.run = fake_run
    ppi.generate_protein_output_dir = lambda cfg, name, mode=None: os.path.join(out_dir, name)
    ppi.create_single_protein_csv = lambda csv_file, col, name, d: os.path.join(d, "single_protein.csv")
    ppi.worker_init_proteina(types.SimpleNamespace(value=worker_index), threading.Lock(), num_gpus)
    for name in ("P1_A", "P2_A"):
        res = ppi.process_single_protein_wrapper(
            (name, "unused.csv", "pdb", None, "cfg", None, False, True, "seq", None, None, False, True))
        assert res["status"] == "success", res
    worker_cvd = os.environ["CUDA_VISIBLE_DEVICES"]
    os.environ.pop("CUDA_VISIBLE_DEVICES")
    if saved[0] is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = saved[0]
    subprocess.run, ppi.generate_protein_output_dir, ppi.create_single_protein_csv = saved[1:]
    return worker_cvd, seen


def test_each_worker_gets_its_own_entry():
    failures = []
    with tempfile.TemporaryDirectory() as d:
        for job_cvd in CASES:
            entries = job_cvd.split(",")
            for k in range(len(entries)):
                worker_cvd, seen = _subprocess_cvd_for_worker(job_cvd, k, len(entries), d)
                ok = worker_cvd == entries[k] and seen == [entries[k], entries[k]]
                print(f"{'PASS' if ok else 'FAIL'} job CVD={job_cvd} worker {k} expected {entries[k]} -> {seen}")
                if not ok:
                    failures.append((job_cvd, k, seen))
    assert not failures, failures


if __name__ == "__main__":
    test_each_worker_gets_its_own_entry()
    print("ALL PASS")
