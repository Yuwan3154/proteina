#!/usr/bin/env python3
"""Evaluate ConFind TopoRef `mpnn_chunk9` (s285k-EMA) on indel & template-sequence ablations on SuperCloud.

Supports two evaluation suites with atomic per-pair JSON outputs and multi-GPU sharding:

1. `--suite bad_afdb` (SuperCloud `bad_afdb-22` synthetic benchmark; apples-to-apples vs ConFind FT & pair TRM):
   - Reads `pairs_indel.jsonl` (rewinds 150, 200, 250 by default) and/or `pairs_ladder.jsonl` (rewind 250).
   - Parses template PDB once and runs Frame2ConFind (`f2s_v384_smoothap-pearson`, fp32) once per template,
     then evaluates every requested `--seq-modes` (`raw`, `mpnnseq`, `masked`, `mut20`) on the identical
     template geometry and contact map.
   - `mpnnseq` loads the real ProteinMPNN-redesigned sequence (record 2, T=1.0) from `synth_{mode}/mpnn/`.

2. `--suite xrun` (Engaging `toporef_xrun` 88 held-out val chains; apples-to-apples vs CB-8, T8, T8b):
   - Reads the compact `mpnn_xrun_88_bundle.pt` containing native atom37/ConFind maps + equal & indel
     template atom37/aatype/orig_idx/precomputed bs=1 Frame2ConFind maps.
   - Evaluates `--xrun-arms` (`equal,indel`) x `--seq-modes` (`raw,masked,mut20`).

For every (pair, seq_mode), runs:
  - Stage-A: `mpnn_chunk9` 50-step ODE rollout (dt=0.02, sc_scale_noise=0.45, K=8 samples, seed=0),
    capturing first & last step `align_logits` + `align_none_logits`.
  - Stage-B: ConFind `c2c` (`final_twin_s29000.ckpt` EMA, 20 steps, SIGMA_DATA=16.0), batched over K samples.
  - Scoring: `USalign pred.pdb native.pdb -TMscore 5` (normalized by native Structure_2), alignment metrics
    (`pq_all`, `pq_pos`, `el_acc`, `el_within1`, `del_acc`), template sequence identity (`seq_id`), and
    (when native ConFind map is present) contact `P@L` and `F1`.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zlib
from collections import defaultdict

import hydra
import lightning as L
import numpy as np
import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import proteinfoundation  # noqa: E402
from proteinfoundation.datasets.atom_features import atom14_features  # noqa: E402
from proteinfoundation.datasets.cath_utils import load_cath_mapping  # noqa: E402
from proteinfoundation.datasets.sse_topology import (  # noqa: E402
    DSSP_HELIX,
    N_PAIR_FEATURES,
    sse_contact_reference,
    sse_structural_pair_features,
)
from proteinfoundation.datasets.topology_reference import TopologyReferenceTransform  # noqa: E402
from proteinfoundation.nn.af3_diffusion import C2C_INFERENCE_STEPS, SIGMA_DATA  # noqa: E402
from proteinfoundation.nn.mpnn_topology_encoder import (  # noqa: E402
    CHUNK_SIZE,
    MPNN_ATOM4_INDICES,
    TEMPLATE_SEQ_MASK_TOKEN,
    TEMPLATE_SEQ_VOCAB,
    chunk9_runs,
)
from proteinfoundation.openfold_stub.np.residue_constants import (  # noqa: E402
    restype_1to3,
    restype_order,
    restypes,
)
from proteinfoundation.proteinflow.contact2coord_trainer import ContactToCoordTrainer  # noqa: E402
from proteinfoundation.proteinflow.proteina import Proteina  # noqa: E402
from proteinfoundation.utils.c2c_dump import write_atom14_pdb  # noqa: E402
from proteinfoundation.utils.constants import PDB_TO_OPENFOLD_INDEX_TENSOR  # noqa: E402
from proteinfoundation.utils.topology_from_structure import parse_structure  # noqa: E402

assert os.path.abspath(proteinfoundation.__file__).startswith(REPO + os.sep), (
    f"proteinfoundation imported from {proteinfoundation.__file__}, not {REPO}"
)

EXP_CFG = "training_contact_tri_v2_confind_mpnn_chunk9"
TRI_SEED = 0
C2C_SEED_BASE = 1234
CONFIND_THRESHOLD = 0.01

# Exact standardization stats extracted from A6000_offsite
# /home/jupyter-chenxi/sse1d_idx/mpnn_chunk9/topology_index_confind_synth_mpnn_chunk9.pt
MPNN_CHUNK9_PAIR_MEAN = [
    0.34172868728637695,
    0.022751586511731148,
    0.028040768578648567,
    0.4524819850921631,
    0.23899109661579132,
    0.10851876437664032,
    0.1972103863954544,
    97.134033203125,
]
MPNN_CHUNK9_PAIR_STD = [
    0.4742891490459442,
    0.052311185747385025,
    0.5114237666130066,
    0.24703241884708405,
    0.23912934958934784,
    0.10888206213712692,
    0.12315817177295685,
    85.25120544433594,
]
MPNN_CHUNK9_ELEM_MEAN = 8.840551376342773
MPNN_CHUNK9_ELEM_STD = 0.9377094507217407

C2C_MODEL_CFG = dict(
    c_s=384,
    c_z=128,
    c_token=768,
    c_atom=128,
    c_atompair=16,
    n_blocks=24,
    n_heads=16,
    n_tri_blocks=4,
    tri_hidden=128,
    transition_n=2,
    atom_blocks=3,
    atom_heads=4,
)

# 6 broken targets excluded from bad_afdb-22 clean16 (matches ProteinEBMalign_tribench/synth_results/broken_targets.txt)
BAF_BROKEN_6 = {"6VQH_f", "7A0S_I", "7A0S_U", "7QEP_L1", "8GZU_42", "7YR6_E"}


def is_broken_baf(pid: str) -> bool:
    return any(pid == b or pid.endswith("_" + b) for b in BAF_BROKEN_6)


def seq_to_aatype(seq: str) -> torch.Tensor:
    return torch.tensor([restype_order.get(ch, 20) for ch in seq.strip()], dtype=torch.long)


def parse_fasta_records(path: str):
    records = []
    hdr, buf = None, []
    with open(path) as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if hdr is not None:
                    records.append((hdr, "".join(buf)))
                hdr = line[1:]
                buf = []
            else:
                buf.append(line)
    if hdr is not None:
        records.append((hdr, "".join(buf)))
    return records


def load_mpnn_redesigned_seq(mpnn_dir: str, template: str, expected_len: int) -> torch.Tensor:
    fas = sorted(glob.glob(os.path.join(mpnn_dir, template, "seqs", "*.fa")))
    assert fas, f"No ProteinMPNN fasta found under {mpnn_dir}/{template}/seqs/"
    recs = parse_fasta_records(fas[0])
    assert len(recs) >= 2, f"Expected >=2 fasta records in {fas[0]}, got {len(recs)}"
    seq = recs[1][1]
    assert len(seq) == expected_len, f"{fas[0]}: redesigned seq len {len(seq)} != Lt {expected_len}"
    return seq_to_aatype(seq)


def mutate_aatype(aatype: torch.Tensor, keep_prob: float, key: str) -> torch.Tensor:
    """Deterministically mutate (1 - keep_prob) of canonical residues to a different canonical AA."""
    rng = np.random.default_rng(zlib.crc32(f"mut{int(round(keep_prob * 100))}:{key}".encode()))
    aa = aatype.clone().cpu().numpy().astype(np.int64)
    L = len(aa)
    do_mut = rng.random(L) >= keep_prob
    for i in range(L):
        if do_mut[i]:
            orig = int(aa[i])
            if 0 <= orig < 20:
                draw = int(rng.integers(0, 19))
                aa[i] = draw if draw < orig else draw + 1
            else:
                aa[i] = int(rng.integers(0, 20))
    return torch.from_numpy(aa)


def apply_seq_mode(
    raw_aatype: torch.Tensor,
    seq_mode: str,
    pair_key: str,
    mpnn_dir: str = None,
    template_name: str = None,
) -> torch.Tensor:
    Lt = int(raw_aatype.shape[0])
    if seq_mode == "raw":
        return raw_aatype.long().clamp(0, 20)
    if seq_mode == "masked":
        out = torch.full((Lt,), TEMPLATE_SEQ_MASK_TOKEN, dtype=torch.long)
        assert bool((out == TEMPLATE_SEQ_MASK_TOKEN).all())
        return out
    if seq_mode == "mut20":
        return mutate_aatype(raw_aatype, keep_prob=0.20, key=pair_key)
    if seq_mode == "mpnnseq":
        assert mpnn_dir and template_name, "mpnnseq requires mpnn_dir and template_name"
        return load_mpnn_redesigned_seq(mpnn_dir, template_name, Lt)
    raise ValueError(f"Unknown seq_mode: {seq_mode}")


def compute_aligned_seq_id(q_aatype: torch.Tensor, t_aatype: torch.Tensor, native_to_new: np.ndarray) -> float:
    q = q_aatype.cpu().numpy()
    t = t_aatype.cpu().numpy()
    n_al, n_eq = 0, 0
    for qi, ti in enumerate(native_to_new.tolist()):
        if 0 <= ti < len(t):
            n_al += 1
            if int(t[ti]) < 20 and int(q[qi]) == int(t[ti]):
                n_eq += 1
    return float(n_eq / n_al) if n_al > 0 else float("nan")


def build_mpnn_chunk9_transform() -> TopologyReferenceTransform:
    """TopologyReferenceTransform configured identically to mpnn_chunk9 training with exact norm stats."""
    tf = TopologyReferenceTransform(
        index_path="__in_memory_mpnn_chunk9_stats__",
        reference_source="synthetic",
        reference_mode="mpnn_chunk9",
        chunk_size=CHUNK_SIZE,
        dssp_def="tmalign_smooth",
        template_seq_mask_prob=0.0,
        tm_range=(0.5, 0.9),
        sse_types=[1, 2],
        element_types=[1],
        elem_features=True,
        max_topology_len=128,
        max_topology_he_len=64,
        sigma_frac=0.0,
        mutate_prob=0.0,
        type_mutate_prob=0.0,
        token_mask_prob=0.0,
        drop_prob=0.0,
        self_fallback=False,
        min_len=1,
    )
    tf._index = {"ids": [], "element_types": [1]}
    tf._id_to_row = {}
    tf._generator = torch.Generator().manual_seed(0)
    tf.has_pair_features = True
    tf._feat_mean = torch.tensor(MPNN_CHUNK9_PAIR_MEAN, dtype=torch.float32)
    tf._feat_std = torch.tensor(MPNN_CHUNK9_PAIR_STD, dtype=torch.float32).clamp(min=1e-6)
    tf._elem_mean = float(MPNN_CHUNK9_ELEM_MEAN)
    tf._elem_std = max(float(MPNN_CHUNK9_ELEM_STD), 1e-6)
    assert tf._feat_mean.numel() == N_PAIR_FEATURES
    return tf


def build_mpnn_chunk9_ref(
    topo_tf: TopologyReferenceTransform,
    full_t: torch.Tensor,
    amask_t: torch.Tensor,
    aatype_t: torch.Tensor,
    cm_tmpl: torch.Tensor,
    Lq: int,
    res_idx_t: torch.Tensor = None,
) -> dict:
    Lt = int(amask_t.shape[0])
    runs = chunk9_runs(Lt, chunk_size=CHUNK_SIZE)
    he_contact, keep = sse_contact_reference(cm_tmpl.float(), runs, keep_types=(DSSP_HELIX,))
    structural = sse_structural_pair_features(cm_tmpl.float(), full_t.float(), amask_t.float(), runs, keep)
    ref = topo_tf.assemble_reference(runs, he_contact, structural, length=Lq, augment=False)
    cap_res = max(int(ref["topology_he_tokens"].numel()) * CHUNK_SIZE, 1)
    L_eff = min(Lt, cap_res)
    ref["template_backbone_coords"] = full_t[:L_eff, list(MPNN_ATOM4_INDICES), :].float()
    ref["template_backbone_mask"] = amask_t[:L_eff, list(MPNN_ATOM4_INDICES)].all(dim=-1).float()
    ref["template_aatype"] = aatype_t[:L_eff].long().clamp(0, TEMPLATE_SEQ_VOCAB - 1)
    if res_idx_t is not None:
        r0 = res_idx_t[:L_eff].long()
        ref["template_residue_idx"] = r0 - r0[0] if r0.numel() > 0 else torch.zeros(0, dtype=torch.long)
    else:
        ref["template_residue_idx"] = torch.arange(L_eff, dtype=torch.long)
    return ref


def structure_atom37(path: str, chain: str = "A"):
    """PDB -> (graph, atom37 coords [L, 37, 3] with unresolved atoms at 0, atom37 mask [L, 37] bool)."""
    g = parse_structure(path, chain=chain)
    coords = g.coords[:, PDB_TO_OPENFOLD_INDEX_TENSOR, :].float()
    amask = g.coord_mask[:, PDB_TO_OPENFOLD_INDEX_TENSOR].bool()
    full = torch.where(amask[..., None], coords, torch.zeros_like(coords))
    return g, full, amask


def f2c_contact_map(full_atom37: torch.Tensor, amask37: torch.Tensor, predictor) -> torch.Tensor:
    """Compute binary ConFind contact map [L, L] via Frame2ConFind (exact precompute_synthetic_topology_index path)."""
    from proteinfoundation.utils import precompute_synthetic_topology_index as builder

    Lt = int(amask37.shape[0])
    x, mask = builder._f2c_inputs(full_atom37[None], amask37)
    probs = predictor.predict_batch(x, mask[None])[:, :Lt, :Lt].float().cpu()
    return (probs[0] >= CONFIND_THRESHOLD).float()


def load_tri_model(ckpt_path: str, store_dir: str, dev: torch.device):
    with hydra.initialize_config_dir(
        os.path.join(REPO, "configs", "experiment_config"), version_base=hydra.__version__
    ):
        cfg_exp = hydra.compose(config_name=EXP_CFG)
    OmegaConf.set_struct(cfg_exp, False)
    cfg_exp.hardware.ngpus_per_node_ = 1
    cfg_exp.hardware.nnodes_ = 1
    cfg_exp.log.log_wandb = False
    cfg_exp.log.checkpoint = False

    with open(ckpt_path, "rb") as fh:
        md5 = hashlib.file_digest(fh, "md5").hexdigest()
    print(f"[tri] {ckpt_path} md5={md5}", flush=True)
    os.makedirs(store_dir, exist_ok=True)
    model = Proteina(cfg_exp, store_dir=store_dir)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, f"missing={missing[:5]} unexpected={unexpected[:5]}"
    model = model.to(dev).eval()
    return model, cfg_exp


def load_c2c_model(ckpt_path: str, dev: torch.device):
    model = ContactToCoordTrainer(model_cfg=C2C_MODEL_CFG)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "ema" in ck, f"{ckpt_path} carries no EMA"
    model.model.load_state_dict(ck["ema"]["params"], strict=True)
    print(
        f"[c2c] EMA(decay={ck['ema'].get('decay')}) from {ckpt_path} "
        f"global_step={ck.get('global_step')} SIGMA_DATA={SIGMA_DATA}",
        flush=True,
    )
    return model.to(dev).eval()


def generate_tri_with_align(
    model: Proteina,
    cfg_exp,
    ref: dict,
    aatype_q: torch.Tensor,
    Lq: int,
    k: int,
    seed: int,
    cath_code_dir: str,
    dev: torch.device,
):
    vs = cfg_exp.validation_sampling
    topo_keys = model._topology_keys()
    topology = {kk: Proteina._stack_topology([ref[kk]] * k, key=kk).to(dev) for kk in topo_keys}
    mask_q = torch.ones((k, Lq), dtype=torch.bool, device=dev)
    res_q = aatype_q[:Lq].long().to(dev)[None].expand(k, Lq).clone()

    cath_code_indices = cath_code_indices_mask = None
    if cfg_exp.training.get("fold_cond", False) and cath_code_dir is not None:
        _, _, _, nC, nA, nT = load_cath_mapping(cath_code_dir)
        cath_code_indices = torch.zeros((k, 1, 3), device=dev, dtype=torch.long)
        cath_code_indices[:, 0, 0] = nC
        cath_code_indices[:, 0, 1] = nA
        cath_code_indices[:, 0, 2] = nT
        cath_code_indices_mask = torch.zeros((k, 1), device=dev, dtype=torch.bool)

    rec = {"n": 0, "first": None, "last": None}

    def _rec(_mod, _inp, out):
        if isinstance(out, dict) and "align_logits" in out:
            cur = {
                "align_logits": out["align_logits"].detach().float().cpu(),
                "align_none_logits": out["align_none_logits"].detach().float().cpu()
                if "align_none_logits" in out
                else None,
            }
            if rec["first"] is None:
                rec["first"] = cur
            rec["last"] = cur
            rec["n"] += 1

    hooks = [
        m.register_forward_hook(_rec)
        for m in {id(m): m for m in (model.nn, getattr(model, "nn_sc", None)) if m is not None}.values()
    ]
    L.seed_everything(seed)
    with torch.no_grad():
        res = model.generate(
            nsamples=k,
            n=Lq,
            dt=float(vs.get("dt", 0.02)),
            self_cond=cfg_exp.training.self_cond,
            cath_code=None,
            cath_code_indices=cath_code_indices,
            cath_code_indices_mask=cath_code_indices_mask,
            residue_type=res_q,
            guidance_weight=1.0,
            autoguidance_ratio=0.0,
            dtype=torch.float32,
            schedule_mode=vs.get("schedule_mode", "uniform"),
            schedule_p=float(vs.get("schedule_p", 1.0)),
            sampling_mode=vs.get("sampling_mode", "sc"),
            sc_scale_noise=float(vs.get("sc_scale_noise", 0.45)),
            sc_scale_score=float(vs.get("sc_scale_score", 1.0)),
            gt_mode="us",
            gt_p=1.0,
            gt_clamp_val=None,
            mask=mask_q,
            x_motif=None,
            fixed_sequence_mask=None,
            fixed_structure_mask=None,
            topology=topology,
            zero_sin_pos_emb=bool(cfg_exp.training.get("zero_sin_pos_emb", False)),
        )
    for h in hooks:
        h.remove()
    assert rec["last"] is not None, "align head produced no output"
    probs = torch.sigmoid(res["contact_map_logits"].detach().float())[:, :Lq, :Lq].cpu().numpy()
    return probs, rec


def score_align(align_dict: dict, native_to_new: np.ndarray, T: int) -> dict:
    """Compute P@Q (all & aligned), exact chunk accuracy, within-1 accuracy, and deletion-NONE accuracy."""
    logits = align_dict["align_logits"]  # [K, Lq, T]
    none_logits = align_dict["align_none_logits"]  # [K, Lq] or None
    K, Lq, T_got = logits.shape
    assert T_got == T, (T_got, T)
    assert len(native_to_new) == Lq, (len(native_to_new), Lq)

    # Ground-truth chunk index in [0..T-1], or T for unaligned/deleted/out-of-cap
    gt = np.full(Lq, T, dtype=np.int64)
    for qi, ti in enumerate(native_to_new.tolist()):
        if ti >= 0:
            c = ti // CHUNK_SIZE
            if c < T:
                gt[qi] = c

    pos_mask = gt < T
    del_mask = gt == T

    if none_logits is not None:
        all_logits = torch.cat([logits, none_logits[..., None]], dim=-1)  # [K, Lq, T+1]
        probs_all = torch.softmax(all_logits, dim=-1).numpy()
        pred_all = all_logits.argmax(dim=-1).numpy()  # [K, Lq]
    else:
        probs_all = np.zeros((K, Lq, T + 1), dtype=np.float32)
        probs_all[..., :T] = torch.softmax(logits, dim=-1).numpy()
        pred_all = logits.argmax(dim=-1).numpy()

    pred_chunk = logits.argmax(dim=-1).numpy()  # [K, Lq] in 0..T-1

    gt_idx = np.broadcast_to(gt[None, :], (K, Lq))
    p_true = np.take_along_axis(probs_all, gt_idx[..., None], axis=-1)[..., 0]  # [K, Lq]

    pq_all = float(p_true.mean())
    pq_pos = float(p_true[:, pos_mask].mean()) if pos_mask.any() else float("nan")
    el_acc = float((pred_chunk[:, pos_mask] == gt[None, pos_mask]).mean()) if pos_mask.any() else float("nan")
    el_within1 = (
        float((np.abs(pred_chunk[:, pos_mask] - gt[None, pos_mask]) <= 1).mean())
        if pos_mask.any()
        else float("nan")
    )
    el_acc_with_none = (
        float((pred_all[:, pos_mask] == gt[None, pos_mask]).mean()) if pos_mask.any() else float("nan")
    )
    del_acc = float((pred_all[:, del_mask] == T).mean()) if del_mask.any() else float("nan")
    return {
        "pq_all": pq_all,
        "pq_pos": pq_pos,
        "el_acc": el_acc,
        "el_within1": el_within1,
        "el_acc_with_none": el_acc_with_none,
        "del_acc": del_acc,
        "n_pos": int(pos_mask.sum()),
        "n_del": int(del_mask.sum()),
        "T": int(T),
    }


def score_contacts(prob_maps: np.ndarray, cm_nat: np.ndarray) -> dict:
    L = int(cm_nat.shape[0])
    iu = np.triu_indices(L, k=6)
    g = (np.asarray(cm_nat, dtype=np.float64)[iu[0], iu[1]] >= 0.5).astype(np.float64)
    pls, f1s = [], []
    for p_mat in prob_maps:
        p = np.asarray(p_mat, dtype=np.float64)[iu[0], iu[1]]
        b = (p >= 0.5).astype(np.float64)
        tp = float((b * g).sum())
        fp = float((b * (1.0 - g)).sum())
        fn = float(((1.0 - b) * g).sum())
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1s.append(2.0 * prec * rec / max(prec + rec, 1e-8))
        k_top = min(L, len(p))
        top_idx = np.argpartition(-p, k_top - 1)[:k_top] if k_top > 0 else np.array([], dtype=int)
        pls.append(float(g[top_idx].mean()) if k_top > 0 else 0.0)
    return {
        "contact_p_at_L": float(np.mean(pls)),
        "contact_f1": float(np.mean(f1s)),
        "contact_p_at_L_samples": [float(x) for x in pls],
        "contact_f1_samples": [float(x) for x in f1s],
    }


def write_backbone_pdb(path: str, atom37: np.ndarray, amask37: np.ndarray, aatype: np.ndarray):
    """Write N, CA, C, O PDB (residues 1..L) from atom37 coordinates for USalign."""
    atom_names = ((0, "N"), (1, "CA"), (2, "C"), (4, "O"))
    lines = []
    serial = 1
    L = int(atom37.shape[0])
    for i in range(L):
        aa = int(aatype[i])
        resname = restype_1to3.get(restypes[aa], "UNK") if 0 <= aa < len(restypes) else "UNK"
        for aidx, aname in atom_names:
            if not bool(amask37[i, aidx]):
                continue
            x, y, z = atom37[i, aidx]
            elem = aname[0]
            lines.append(
                f"ATOM  {serial:5d}  {aname:<3s} {resname:>3s} A{i + 1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {elem}\n"
            )
            serial += 1
    lines.append("END\n")
    with open(path, "w") as fh:
        fh.writelines(lines)


def run_usalign(mobile_pdb: str, ref_native_pdb: str, usalign: str, seq_dependent: bool = True) -> float:
    """Return TM-score normalized by Structure_2 (= ref_native_pdb)."""
    cmd = [usalign, mobile_pdb, ref_native_pdb]
    if seq_dependent:
        cmd.extend(["-TMscore", "5"])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    for ln in r.stdout.splitlines():
        if "TM-score=" in ln and "Structure_2" in ln:
            m = re.search(r"TM-score=\s*([0-9.]+)", ln)
            if m:
                return float(m.group(1))
    raise RuntimeError(
        f"USalign failed on {mobile_pdb} vs {ref_native_pdb} (seq_dep={seq_dependent}): "
        f"rc={r.returncode} stdout={r.stdout[:300]} stderr={r.stderr[:200]}"
    )


def fold_batch_and_tm(
    c2c: ContactToCoordTrainer,
    probs: np.ndarray,
    aatype_q: torch.Tensor,
    Lq: int,
    c2c_seed: int,
    native_pdb: str,
    usalign: str,
    tmp_dir: str,
    tag: str,
    dev: torch.device,
) -> list:
    """Batched Stage-B c2c rollout for K contact maps + USalign -TMscore 5 vs native."""
    K = int(probs.shape[0])
    # Chunk to <=4 for L>220 to keep V100-32GB memory comfortably under 15 GB.
    chunk = 4 if Lq > 220 else K
    tms = []
    aa_1 = aatype_q[:Lq].long().to(dev)
    for start in range(0, K, chunk):
        end = min(start + chunk, K)
        bs = end - start
        mask = torch.ones((bs, Lq), device=dev)
        aa = aa_1[None].expand(bs, Lq).contiguous()
        ref_feats, ref_pos, a2t, amask, ruid = atom14_features(aa, mask)
        contacts = torch.as_tensor(probs[start:end], dtype=torch.float32, device=dev)[:, :Lq, :Lq].contiguous()
        with torch.no_grad():
            s, z, _ = c2c.model.encode(contacts, aa, mask)
            torch.manual_seed(c2c_seed + start * 1000)
            coords = c2c.model.rollout(s, z, mask, ref_feats, ref_pos, a2t, amask, ruid, n_steps=C2C_INFERENCE_STEPS)
        c14 = coords.reshape(bs, Lq, 14, 3).float().cpu().numpy()
        for j in range(bs):
            pred_pdb = os.path.join(tmp_dir, f"{tag}_s{start + j}.pdb")
            write_atom14_pdb(pred_pdb, c14[j], aatype_q[:Lq], torch.ones(Lq))
            tms.append(run_usalign(pred_pdb, native_pdb, usalign, seq_dependent=True))
            os.remove(pred_pdb)
    return tms


def atomic_write_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)


def run_suite_bad_afdb(args, dev: torch.device):
    from Frame2ConFind.inference.api import Frame2ConFindPredictor

    seq_modes = [s.strip() for s in args.seq_modes.split(",") if s.strip()]
    arm_specs = [s.strip() for s in args.baf_arms.split(";") if s.strip()]
    # Format of baf_arms: e.g. "indel:150,200,250;ladder:250"
    jobs = []
    for spec in arm_specs:
        mode, rws_str = spec.split(":")
        rws = {int(x) for x in rws_str.split(",") if x.strip()}
        pfile = os.path.join(args.baf_data_root, "synth_tri", f"pairs_{mode}.jsonl")
        rows = [json.loads(l) for l in open(pfile) if l.strip()]
        sub = [r for r in rows if int(r["rewind"]) in rws]
        sub.sort(key=lambda r: (int(r["rewind"]), r["pid"], r["template"]))
        for r in sub:
            jobs.append((mode, r))

    my_jobs = [j for idx, j in enumerate(jobs) if idx % args.n_shards == args.shard]
    print(
        f"[shard {args.shard}/{args.n_shards}] bad_afdb: {len(my_jobs)}/{len(jobs)} template pairs "
        f"x seq_modes={seq_modes}",
        flush=True,
    )

    # Check if all work for this shard is already done before loading models.
    pending = []
    for mode, r in my_jobs:
        needed = [
            sm
            for sm in seq_modes
            if not os.path.exists(os.path.join(args.out, f"baf_{mode}_{sm}", f"{r['pid']}__{r['template']}.json"))
        ]
        if needed:
            pending.append((mode, r, needed))
    if not pending:
        print(f"[shard {args.shard}] All bad_afdb outputs already complete!", flush=True)
        return

    topo_tf = build_mpnn_chunk9_transform()
    tri, cfg_exp = load_tri_model(args.tri_ckpt, os.path.join(args.out, f".store_sh{args.shard}"), dev)
    c2c = load_c2c_model(args.c2c_ckpt, dev)
    f2c = Frame2ConFindPredictor(
        checkpoint=os.path.join(args.f2c_ckpt_dir, "best.pt"),
        amp_dtype=args.f2c_dtype,
        compile_model=False,
    )
    print(f"[shard {args.shard}] Loaded tri + c2c + f2c; processing {len(pending)} pending templates", flush=True)

    # Cache sorted pid list for deterministic c2c seeds & plan json cache.
    all_pids = sorted({r["pid"] for _, r in jobs})
    pid_to_idx = {p: i for i, p in enumerate(all_pids)}
    plan_cache = {}

    t_start = time.time()
    with tempfile.TemporaryDirectory(prefix=f"mpnn_baf_sh{args.shard}_") as tmp_dir:
        for j_idx, (mode, r, needed_modes) in enumerate(pending):
            t0 = time.time()
            pid = r["pid"]
            tmpl = r["template"]
            rw = int(r["rewind"])
            Lq = int(r["Lq"])
            Lt = int(r["Lt"])
            q_aa = seq_to_aatype(r["qs"])
            assert int(q_aa.shape[0]) == Lq, (pid, len(q_aa), Lq)

            # Ground truth native_to_new mapping
            if mode == "indel":
                if pid not in plan_cache:
                    plan_path = os.path.join(args.baf_data_root, "synth_indel", "plans", f"{pid}.json")
                    plan_cache[pid] = json.load(open(plan_path))
                native_to_new = np.asarray(plan_cache[pid]["native_to_new"], dtype=np.int64)
            else:
                native_to_new = np.arange(Lq, dtype=np.int64)
            assert len(native_to_new) == Lq, (pid, mode, len(native_to_new), Lq)

            # Parse template PDB + Frame2ConFind ONCE across all seq_modes
            g_t, full_t, amask_t = structure_atom37(r["tpath"], chain="A")
            assert int(amask_t.shape[0]) == Lt, (tmpl, amask_t.shape[0], Lt)
            raw_t_aa = torch.as_tensor(g_t.residue_type, dtype=torch.long).clamp(0, 20)
            cm_f2c = f2c_contact_map(full_t, amask_t, f2c)
            tmpl_tm = run_usalign(r["tpath"], r["qpath"], args.usalign, seq_dependent=False)
            mpnn_dir = os.path.join(args.baf_data_root, f"synth_{mode}", "mpnn")

            c2c_seed = C2C_SEED_BASE + pid_to_idx[pid] * 100 + rw

            for sm in needed_modes:
                t_aa = apply_seq_mode(
                    raw_t_aa, sm, pair_key=f"baf_{mode}:{pid}:{tmpl}", mpnn_dir=mpnn_dir, template_name=tmpl
                )
                seq_id = compute_aligned_seq_id(q_aa, t_aa, native_to_new)
                ref = build_mpnn_chunk9_ref(topo_tf, full_t, amask_t, t_aa, cm_f2c, Lq)
                if sm == "masked":
                    assert bool((ref["template_aatype"] == TEMPLATE_SEQ_MASK_TOKEN).all())
                T = int(ref["topology_he_tokens"].numel())

                probs, align_rec = generate_tri_with_align(
                    tri, cfg_exp, ref, q_aa, Lq, args.k, TRI_SEED, args.cath_code_dir, dev
                )
                align_last = score_align(align_rec["last"], native_to_new, T)
                align_first = score_align(align_rec["first"], native_to_new, T)
                tms = fold_batch_and_tm(
                    c2c, probs, q_aa, Lq, c2c_seed, r["qpath"], args.usalign, tmp_dir, f"{pid}_{tmpl}_{sm}", dev
                )

                rec_out = {
                    "suite": "bad_afdb",
                    "arm": f"baf_{mode}_{sm}",
                    "mode": mode,
                    "seq_mode": sm,
                    "pid": pid,
                    "template": tmpl,
                    "rewind": rw,
                    "sample": int(r["sample"]),
                    "clean16": not is_broken_baf(pid),
                    "Lq": Lq,
                    "Lt": Lt,
                    "template_tm": float(tmpl_tm),
                    "seq_id_aligned": float(seq_id),
                    "tm_mean": float(np.mean(tms)),
                    "tm_median": float(np.median(tms)),
                    "tm_max": float(np.max(tms)),
                    "tm_samples": [float(x) for x in tms],
                    "align_last": align_last,
                    "align_first": align_first,
                }
                out_path = os.path.join(args.out, f"baf_{mode}_{sm}", f"{pid}__{tmpl}.json")
                atomic_write_json(out_path, rec_out)

            if (j_idx + 1) % 5 == 0 or j_idx == 0 or (j_idx + 1) == len(pending):
                el = time.time() - t_start
                print(
                    f"[shard {args.shard}] {j_idx + 1}/{len(pending)} {mode}/{tmpl} (Lq={Lq}, Lt={Lt}, "
                    f"tmpl_tm={tmpl_tm:.3f}) in {time.time() - t0:.1f}s (elapsed {el / 60:.1f}m)",
                    flush=True,
                )


def run_suite_xrun(args, dev: torch.device):
    bundle = torch.load(args.xrun_bundle, map_location="cpu", weights_only=False)
    stems = sorted(bundle["stems"])
    xrun_arms = [s.strip() for s in args.xrun_arms.split(",") if s.strip()]
    seq_modes = [s.strip() for s in args.seq_modes.split(",") if s.strip()]

    my_stems = [s for idx, s in enumerate(stems) if idx % args.n_shards == args.shard]
    print(
        f"[shard {args.shard}/{args.n_shards}] xrun: {len(my_stems)}/{len(stems)} chains "
        f"x arms={xrun_arms} x seq_modes={seq_modes}",
        flush=True,
    )

    pending = []
    for stem in my_stems:
        needed = []
        for arm in xrun_arms:
            for sm in seq_modes:
                p = os.path.join(args.out, f"xrun_{arm}_{sm}", f"{stem}.json")
                if not os.path.exists(p):
                    needed.append((arm, sm))
        if needed:
            pending.append((stem, needed))
    if not pending:
        print(f"[shard {args.shard}] All xrun outputs already complete!", flush=True)
        return

    topo_tf = build_mpnn_chunk9_transform()
    tri, cfg_exp = load_tri_model(args.tri_ckpt, os.path.join(args.out, f".store_sh{args.shard}"), dev)
    c2c = load_c2c_model(args.c2c_ckpt, dev)
    stem_to_idx = {s: i for i, s in enumerate(stems)}

    t_start = time.time()
    with tempfile.TemporaryDirectory(prefix=f"mpnn_xrun_sh{args.shard}_") as tmp_dir:
        for c_idx, (stem, needed) in enumerate(pending):
            t0 = time.time()
            entry = bundle["chains"][stem]
            Lq = int(entry["Lq"])
            q_aa = entry["q_aatype"].long()
            q_cm = entry["q_cm_confind"].numpy()
            nat_pdb = os.path.join(tmp_dir, f"nat_{stem}.pdb")
            write_backbone_pdb(
                nat_pdb,
                entry["q_atom37"].float().numpy(),
                entry["q_amask37"].numpy(),
                q_aa.numpy(),
            )
            c2c_seed = C2C_SEED_BASE + stem_to_idx[stem]

            for arm, sm in needed:
                te = entry[arm]
                Lt = int(te["Lt"])
                full_t = te["atom37"].float()
                amask_t = te["amask37"].bool()
                raw_t_aa = te["aatype"].long()
                res_idx_t = te["res_idx"].long()
                cm_t = te["cm_f2c"].float()

                if arm == "indel":
                    orig_idx = te["orig_idx"].long().numpy()
                    native_to_new = np.full(Lq, -1, dtype=np.int64)
                    for ti, qi in enumerate(orig_idx.tolist()):
                        if 0 <= qi < Lq:
                            native_to_new[qi] = ti
                else:
                    native_to_new = np.arange(Lq, dtype=np.int64)

                t_aa = apply_seq_mode(raw_t_aa, sm, pair_key=f"xrun_{arm}:{stem}")
                seq_id = compute_aligned_seq_id(q_aa, t_aa, native_to_new)
                ref = build_mpnn_chunk9_ref(topo_tf, full_t, amask_t, t_aa, cm_t, Lq, res_idx_t=res_idx_t)
                if sm == "masked":
                    assert bool((ref["template_aatype"] == TEMPLATE_SEQ_MASK_TOKEN).all())
                T = int(ref["topology_he_tokens"].numel())

                probs, align_rec = generate_tri_with_align(
                    tri, cfg_exp, ref, q_aa, Lq, args.k, TRI_SEED, args.cath_code_dir, dev
                )
                align_last = score_align(align_rec["last"], native_to_new, T)
                align_first = score_align(align_rec["first"], native_to_new, T)
                c_stats = score_contacts(probs, q_cm)
                tms = fold_batch_and_tm(
                    c2c, probs, q_aa, Lq, c2c_seed, nat_pdb, args.usalign, tmp_dir, f"{stem}_{arm}_{sm}", dev
                )

                rec_out = {
                    "suite": "xrun",
                    "arm": f"xrun_{arm}_{sm}",
                    "xrun_arm": arm,
                    "seq_mode": sm,
                    "stem": stem,
                    "Lq": Lq,
                    "Lt": Lt,
                    "rewind": int(te["rewind"]),
                    "template_tm": float(te["tm_native"]),
                    "seq_id_aligned": float(seq_id),
                    "tm_mean": float(np.mean(tms)),
                    "tm_median": float(np.median(tms)),
                    "tm_max": float(np.max(tms)),
                    "tm_samples": [float(x) for x in tms],
                    "contact_p_at_L": c_stats["contact_p_at_L"],
                    "contact_f1": c_stats["contact_f1"],
                    "align_last": align_last,
                    "align_first": align_first,
                }
                out_path = os.path.join(args.out, f"xrun_{arm}_{sm}", f"{stem}.json")
                atomic_write_json(out_path, rec_out)

            os.remove(nat_pdb)
            if (c_idx + 1) % 3 == 0 or c_idx == 0 or (c_idx + 1) == len(pending):
                el = time.time() - t_start
                print(
                    f"[shard {args.shard}] xrun {c_idx + 1}/{len(pending)} {stem} (Lq={Lq}, "
                    f"done {len(needed)} arms) in {time.time() - t0:.1f}s (elapsed {el / 60:.1f}m)",
                    flush=True,
                )


def boot_ci(vals, n_boot=2000, seed=0):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_outputs(out_dir: str):
    lines = []

    # 1. toporef_xrun summary
    xrun_dirs = sorted(glob.glob(os.path.join(out_dir, "xrun_*")))
    if xrun_dirs:
        lines.append("=== toporef_xrun (n=88 held-out val chains, K=8 samples, USalign -TMscore 5) ===")
        lines.append(
            f"{'arm':<22s} {'n':>3s} {'seq_id':>7s} {'tmpl_TM':>7s} {'TM_mean [95% CI]':>24s} "
            f"{'TM_med':>7s} {'TM>=0.5':>9s} {'P@L':>6s} {'F1':>6s} {'P@Q+':>6s} {'el_acc':>7s} {'+-1':>6s} {'del_N':>6s}"
        )
        for d in xrun_dirs:
            name = os.path.basename(d)
            recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "*.json")))]
            if not recs:
                continue
            tms = [r["tm_mean"] for r in recs]
            mu, lo, hi = boot_ci(tms)
            med = float(np.median(tms))
            n50 = sum(1 for x in tms if x >= 0.5)
            seq_id = float(np.nanmean([r["seq_id_aligned"] for r in recs]))
            ttm = float(np.nanmean([r["template_tm"] for r in recs]))
            pl = float(np.nanmean([r["contact_p_at_L"] for r in recs]))
            f1 = float(np.nanmean([r["contact_f1"] for r in recs]))
            pqp = float(np.nanmean([r["align_last"]["pq_pos"] for r in recs]))
            acc = float(np.nanmean([r["align_last"]["el_acc"] for r in recs]))
            w1 = float(np.nanmean([r["align_last"]["el_within1"] for r in recs]))
            dels = [r["align_last"]["del_acc"] for r in recs if np.isfinite(r["align_last"]["del_acc"])]
            del_a = float(np.mean(dels)) if dels else float("nan")
            lines.append(
                f"{name:<22s} {len(recs):3d} {seq_id:7.3f} {ttm:7.4f} {mu:7.4f} [{lo:.4f},{hi:.4f}] "
                f"{med:7.4f} {n50:3d}/{len(recs):<3d}  {pl:6.4f} {f1:6.4f} {pqp:6.4f} {acc:7.4f} {w1:6.4f} {del_a:6.4f}"
            )
        lines.append("  Baselines (toporef_xrun, n=88): equal CB-8=0.531, T8=0.583, T8b=0.562 | indel CB-8=0.433 (25/88), T8=0.537 (54/88), T8b=0.531 (49/88)")
        lines.append("")

    # 2. bad_afdb-22 summary
    baf_dirs = sorted(glob.glob(os.path.join(out_dir, "baf_*")))
    if baf_dirs:
        lines.append("=== bad_afdb-22 (22 targets x 4 draws = 88/rw; clean16 = 64/rw; K=8 samples, USalign -TMscore 5) ===")
        for pop_name, filt in [("clean16", lambda r: bool(r["clean16"])), ("all22", lambda r: True)]:
            lines.append(f"\n--- Population: {pop_name} ---")
            lines.append(
                f"{'arm':<22s} {'rw':>4s} {'n':>3s} {'seq_id':>7s} {'ceil':>6s} {'TM_mean [95% CI]':>24s} "
                f"{'TM_med':>7s} {'TM>=0.5':>9s} {'P@Q':>6s} {'P@Q+':>6s} {'el_acc':>7s} {'+-1':>6s} {'del_N':>6s}"
            )
            for d in baf_dirs:
                name = os.path.basename(d)
                recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "*.json")))]
                by_rw = defaultdict(list)
                for r in recs:
                    if filt(r):
                        by_rw[int(r["rewind"])].append(r)
                for rw in sorted(by_rw.keys()):
                    sub = by_rw[rw]
                    tms = [r["tm_mean"] for r in sub]
                    mu, lo, hi = boot_ci(tms)
                    med = float(np.median(tms))
                    n50 = sum(1 for x in tms if x >= 0.5)
                    seq_id = float(np.nanmean([r["seq_id_aligned"] for r in sub]))
                    ceil = float(np.nanmean([r["template_tm"] for r in sub]))
                    pqa = float(np.nanmean([r["align_last"]["pq_all"] for r in sub]))
                    pqp = float(np.nanmean([r["align_last"]["pq_pos"] for r in sub]))
                    acc = float(np.nanmean([r["align_last"]["el_acc"] for r in sub]))
                    w1 = float(np.nanmean([r["align_last"]["el_within1"] for r in sub]))
                    dels = [r["align_last"]["del_acc"] for r in sub if np.isfinite(r["align_last"]["del_acc"])]
                    del_a = float(np.mean(dels)) if dels else float("nan")
                    lines.append(
                        f"{name:<22s} {rw:4d} {len(sub):3d} {seq_id:7.3f} {ceil:6.3f} {mu:7.4f} [{lo:.4f},{hi:.4f}] "
                        f"{med:7.4f} {n50:3d}/{len(sub):<3d}  {pqa:6.3f} {pqp:6.3f} {acc:7.3f} {w1:6.3f} {del_a:6.3f}"
                    )
        lines.append(
            "\n  Baselines (tri_synth_bench/analysis/tables.tsv):\n"
            "    clean16 indel:  r150 ceil=0.765 ConFindFT=0.376(12/64) TRM_mpnn=0.507(35/64) | r200 ceil=0.642 FT=0.377(13/64) TRM=0.477(29/64) | r250 ceil=0.506 FT=0.338(9/64) TRM=0.373(4/64)\n"
            "    all22   indel:  r150 ceil=0.706 ConFindFT=0.347(14/88) TRM_mpnn=0.410(35/88) | r200 ceil=0.577 FT=0.350(14/88) TRM=0.381(29/88) | r250 ceil=0.455 FT=0.316(9/88) TRM=0.302(4/88)\n"
            "    clean16 ladder: r250 ceil=0.656 ConFindFT=0.517(33/64) TRM_mpnn=0.584(48/64) | all22 ladder r250 ceil=0.573 FT=0.446(33/88) TRM=0.457(48/88)"
        )

    report = "\n".join(lines) + "\n"
    print(report, flush=True)
    with open(os.path.join(out_dir, "summary.txt"), "w") as fh:
        fh.write(report)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["bad_afdb", "xrun", "summarize"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tri-ckpt", default="/home/gridsan/cou/tri_synth_bench/mpnn_indel_eval/ckpt/s285k-EMA.ckpt")
    ap.add_argument("--c2c-ckpt", default="/home/gridsan/cou/tri_synth_bench/inputs/final_twin_s29000.ckpt")
    ap.add_argument("--f2c-ckpt-dir", default="/home/gridsan/cou/Frame2ConFind/runs/f2s_v384_smoothap-pearson")
    ap.add_argument("--f2c-dtype", default="fp32")
    ap.add_argument("--cath-code-dir", default="/home/gridsan/cou/proteina/data/cath_shared")
    ap.add_argument("--usalign", default="/home/gridsan/cou/.local/bin/USalign")
    ap.add_argument("--baf-data-root", default="/home/gridsan/cou/ProteinEBMalign_data")
    ap.add_argument("--baf-arms", default="indel:150,200,250;ladder:250")
    ap.add_argument("--xrun-bundle", default="/home/gridsan/cou/tri_synth_bench/mpnn_indel_eval/mpnn_xrun_88_bundle.pt")
    ap.add_argument("--xrun-arms", default="equal,indel")
    ap.add_argument("--seq-modes", default="raw,mpnnseq,masked")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.suite == "summarize":
        summarize_outputs(args.out)
        return

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.suite == "bad_afdb":
        run_suite_bad_afdb(args, dev)
    elif args.suite == "xrun":
        run_suite_xrun(args, dev)


if __name__ == "__main__":
    main()
