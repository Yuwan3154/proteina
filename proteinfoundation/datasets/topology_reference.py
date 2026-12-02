# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary

"""Attaches a retrieved, augmented topology reference to each training example.

The reference is another chain's fold description, not the query's own: a chain is drawn from the
query's 25%-identity cluster, excluding mates that share its sequence, so the model learns to
realise a topology it is given rather than to copy itself. Chains with no different-sequence mate
(6.66% of the training split, measured) fall back to their own topology.

Everything the transform needs comes from a precomputed flat index, so no second .pt is read per
sample. Element positions are rescaled from the template's length onto the query's, which is what
lets cross-attention relate a topology element to a query residue at all.

reference_source="synthetic" replaces the cluster draw with a partially-diffused variant of the
query's OWN structure (a synthetic template, TM to the native inside a configured range), read
from an index built by utils/precompute_synthetic_topology_index.py. Every chain then has a
non-self reference regardless of cluster size; a chain that still has none falls back to the
unconditional MASK reference and says so loudly (topology_missing_ref = 1 + a warning).
"""

import io
import mmap
import os
import zlib
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch_geometric.transforms as T
from loguru import logger
from torch_geometric.data import Data

from proteinfoundation.datasets.sse_topology import (
    DSSP_GAP,
    DSSP_HELIX,
    DSSP_LOOP,
    DSSP_STRAND,
    MASK_TOKEN,
    N_PAIR_FEATURES,
    PAIR_FEATURE_NAMES,
    SSE_TYPES,
    STRUCTURAL_PAIR_FEATURES,
    SSEAlphabet,
    circuit_topology_features,
    dssp_to_runs,
    element_lengths,
    element_positions,
    perturb_runs,
    runs_to_spans,
    sse_sequence_gap,
)
from proteinfoundation.nn.mpnn_topology_encoder import (
    MPNN_ATOM4_INDICES,
    TEMPLATE_SEQ_MASK_TOKEN,
    TEMPLATE_SEQ_PAD_TOKEN,
)
try:
    from proteinfoundation.datasets.transforms import SeqresIndexError
except ImportError:
    class SeqresIndexError(KeyError):
        pass
from proteinfoundation.utils.dssp_utils import compute_tmalign_dssp, smooth_tmalign_dssp

# Sentinel written to graph.topology_ref_id when the sample is unconditioned (dropped, no index
# row, or -- under require_nonself -- no non-self template available). Downstream, a sample is
# SELF-referenced iff topology_ref_id == its own protein_id, and unconditioned iff it is this.
MASK_REF_ID = "MASK"

# Value of ref_align_target (a RESIDUE-axis tensor, so it is padded like the residues rather than
# like the topology_* keys) for a query residue that USalign leaves unaligned (or aligned to a
# reference element beyond the helix/strand cap). Also what the dense collate pads with.
ALIGN_NONE = -1


class TopologyReferenceTransform(T.BaseTransform):
    """Adds topology_tokens / topology_pos / topology_he_* to a graph.

    Args:
        index_path: file written by precompute_topology_index.py.
        max_topology_len: element axis is truncated to this; sequences longer than it lose their
            tail rather than silently reshaping the batch.
        max_topology_he_len: same, for the helix/strand axis of the 2D reference.
        sigma_frac: augmentation sigma as a fraction of each element's own length.
        mutate_prob: per-element probability of being perturbed.
        drop_prob: probability of replacing the whole reference with MASK, so the model can also
            run unconditioned (needed for classifier-free guidance at sampling time).
        self_fallback: use the query's own topology when no valid template exists.
        require_nonself: drop to MASK rather than ever returning the query's own
            topology. For the non-self validation arm.
        reference_source: "cluster" (a same-cluster, different-sequence chain -- the original
            scheme) or "synthetic" (a partially-diffused variant of the query's OWN native from a
            synthetic-template index; see utils/precompute_synthetic_topology_index). In synthetic
            mode the index groups each chain with its template rows, and the draw is uniform over
            the rows whose template-vs-native TM lies in ``tm_range``.
        tm_range: (lo, hi), inclusive, synthetic mode only.
        sse_types: DSSP types the token alphabet encodes. (1, 2) = helix+strand only, vocab 44,
            for a model that never reads loop tokens (tri).
        type_mutate_prob: augmentation -- per-element probability of flipping helix <-> strand.
        token_mask_prob: augmentation -- per-element probability of replacing the helix/strand
            token by MASK; the pre-mask token is emitted as ``topology_he_tokens_target`` for a
            masked-token loss. Both rates default to 0 = mechanism skipped, bit-identical output.
        element_types: DSSP types that are ELEMENTS of the 2D reference (the T axis). Default helix + strand, the
            original; T8 adds loops (user 2026-10-09). Must equal the index's own ``element_types`` when it records one.
        single_token_types: alphabet types with one token regardless of length (T8: loops).
        elem_features: emit ``topology_he_elem_feat`` [T, 1] = element length, standardised by the index's
            ``elem_feature_mean`` / ``elem_feature_std`` (T8, user 2026-10-09: "Add a per-element length feature").
        placeholder_span: span the dropped / masked reference's midpoints are spread over. "length" = the query's
            modelled length L (T8); "seqres" = the query's SEQRES span last - first + 1, from
            ``graph.residue_seqres_idx`` (T8b, user 2026-10-20; needs SeqresIndexTransform before this one).
        chunk_ss_target: reference_mode='mpnn_chunk9' only. Emit ``topology_chunk_ss_target`` [T, chunk_size] for the masked-chunk
            secondary-structure loss: on every chunk that token masking hid, 1 + the residue's stored DSSP class (1 loop, 2 helix,
            3 strand); 0 = no loss. Without the flag the key is all zero.
        use_template_seq: reference_mode='mpnn_chunk9' only. False hides the template sequence (every residue MASK) on every path,
            validation included, so the chunk reference carries structure only, like the SSE-element reference.
    """

    def __init__(
        self,
        index_path: str,
        max_topology_len: int = 128,
        max_topology_he_len: int = 64,
        sigma_frac: float = 0.15,
        mutate_prob: float = 0.3,
        drop_prob: float = 0.0,
        self_fallback: bool = True,
        require_nonself: bool = False,
        exact_max: int = 10,
        bin_step: int = 2,
        catch_all_above: int = 30,
        min_len: int = 1,
        seed: int = 0,
        reference_source: str = "cluster",
        tm_range: Tuple[float, float] = (0.5, 0.9),
        sse_types: Sequence[int] = SSE_TYPES,
        type_mutate_prob: float = 0.0,
        token_mask_prob: float = 0.0,
        drop_ref_len_range: Sequence[int] = (5, 39),
        element_types: Sequence[int] = (DSSP_HELIX, DSSP_STRAND),
        single_token_types: Sequence[int] = (),
        elem_features: bool = False,
        index_mmap: bool = True,
        placeholder_span: str = "length",
        reference_mode: str = "sse",
        chunk_size: int = 9,
        dssp_def: str = "tmalign_smooth",
        template_seq_mask_prob: float = 0.25,
        template_pool_dir: Optional[str] = None,
        chain_alias_path: Optional[str] = None,
        native_pack_path: Optional[str] = None,
        stats_override_path: Optional[str] = None,
        chunk_ss_target: bool = False,
        use_template_seq: bool = True,
    ):
        if reference_source not in ("cluster", "synthetic"):
            raise ValueError(f"reference_source must be 'cluster' or 'synthetic', got {reference_source!r}")
        if reference_mode not in ("sse", "mpnn_chunk9"):
            raise ValueError(f"reference_mode must be 'sse' or 'mpnn_chunk9', got {reference_mode!r}")
        if dssp_def not in ("h_bond", "tmalign", "tmalign_smooth"):
            raise ValueError(f"dssp_def must be 'h_bond', 'tmalign', or 'tmalign_smooth', got {dssp_def!r}")
        if not 0.0 <= float(template_seq_mask_prob) <= 1.0:
            raise ValueError(f"template_seq_mask_prob must be in [0, 1], got {template_seq_mask_prob}")
        self.reference_mode = reference_mode
        self.chunk_size = int(chunk_size)
        self.dssp_def = dssp_def
        self.template_seq_mask_prob = float(template_seq_mask_prob)
        self.template_pool_dir = template_pool_dir
        self.chain_alias_path = chain_alias_path
        self.native_pack_path = native_pack_path
        self.stats_override_path = stats_override_path
        if chunk_ss_target and reference_mode != "mpnn_chunk9":
            raise ValueError(f"chunk_ss_target needs reference_mode='mpnn_chunk9', got {reference_mode!r}")
        self.chunk_ss_target = bool(chunk_ss_target)
        self.use_template_seq = bool(use_template_seq)
        self._allow_element_type_mismatch = False
        self._alias_map = None
        self._pack_idx = None
        self._pack_mm = None
        self._pack_fh = None
        self.index_path = index_path
        self.max_topology_len = max_topology_len
        self.max_topology_he_len = max_topology_he_len
        self.sigma_frac = sigma_frac
        self.mutate_prob = mutate_prob
        self.drop_prob = drop_prob
        self.self_fallback = self_fallback
        # Validation-only: refuse the self-reference entirely, so the arm measures
        # template threading rather than the model's ability to copy the answer.
        self.require_nonself = require_nonself
        self.reference_source = reference_source
        self.tm_range = (float(tm_range[0]), float(tm_range[1]))
        self.type_mutate_prob = float(type_mutate_prob)
        self.token_mask_prob = float(token_mask_prob)
        # Element count of a DROPPED (fully masked) reference, drawn uniformly in this inclusive
        # range. Default = the p5-p95 of what training actually serves, MEASURED over 1,500
        # references on the v3 index (job 22502519): p5 5, p25 12, median 20, p75 27, p95 39.
        # (lo, hi) = (1, 1) reproduces the old single-token behaviour.
        self.drop_ref_len_range = (int(drop_ref_len_range[0]), int(drop_ref_len_range[1]))
        if self.drop_ref_len_range[0] > self.drop_ref_len_range[1]:
            raise ValueError(f"drop_ref_len_range must be (lo, hi) with lo <= hi, got {drop_ref_len_range}")
        self.alphabet = SSEAlphabet(
            exact_max=exact_max, bin_step=bin_step, catch_all_above=catch_all_above, min_len=min_len,
            types=tuple(int(t) for t in sse_types),
            single_token_types=tuple(int(t) for t in single_token_types),
        )
        self.element_types = tuple(int(t) for t in element_types)
        if not set(self.element_types) <= set(self.alphabet.types):
            raise ValueError(f"element_types {self.element_types} must all be tokenised by the alphabet {self.alphabet.types}")
        self.elem_features = bool(elem_features)
        if placeholder_span not in ("length", "seqres"):
            raise ValueError(f"placeholder_span must be 'length' or 'seqres', got {placeholder_span!r}")
        self.placeholder_span = placeholder_span
        self._elem_mean, self._elem_std = 0.0, 1.0
        self.seed = seed
        self.index_mmap = bool(index_mmap)  # False: the index is read into RAM (a datamodule that preloads it in the parent shares it with forked workers)
        self._index = None
        self._id_to_row = None
        self._generator = None
        self._generator_pid = None
        self.has_pair_features = False
        self._feat_mean = torch.zeros(N_PAIR_FEATURES)
        self._feat_std = torch.ones(N_PAIR_FEATURES)

    # The index is loaded lazily so it is materialised once per process and inherited by forked
    # dataloader workers rather than being deserialised in each of them.
    def _ensure_loaded(self) -> None:
        if self._index is not None:
            if self._generator_pid != os.getpid():  # a forked worker of a transform whose index the parent loaded: its own random stream
                self._generator = torch.Generator().manual_seed((self.seed + torch.initial_seed()) % (2**63))
                self._generator_pid = os.getpid()
            return
        # mmap: the index carries a per-element-pair feature block, so a resident copy in each of
        # the dataloader workers would multiply a multi-gigabyte allocation by num_workers. Memory
        # mapping leaves it in the page cache, shared by every worker.
        index = torch.load(self.index_path, map_location="cpu", weights_only=False, mmap=self.index_mmap)
        # validated BEFORE it is kept: a failed check must not leave a half-initialised transform behind
        built = tuple(int(t) for t in index.get("element_types", (DSSP_HELIX, DSSP_STRAND)))
        if sorted(built) != sorted(self.element_types) and not self._allow_element_type_mismatch:
            raise ValueError(f"{self.index_path} was built with element_types {built}, the transform asks for "
                             f"{self.element_types}; the stored element contacts / features / alignment targets would not line up")
        if self.elem_features:
            self._elem_mean = float(index["elem_feature_mean"])
            self._elem_std = max(float(index["elem_feature_std"]), 1e-6)
        self._index = index
        self._id_to_row = {s: i for i, s in enumerate(self._index["ids"])}
        # Mixed with torch's per-worker seed: every dataloader worker calls this with the same
        # self.seed, so a bare manual_seed would give all of them one identical stream of template
        # choices, jitter and dropout decisions.
        self._generator = torch.Generator().manual_seed(
            (self.seed + torch.initial_seed()) % (2**63)
        )
        self._generator_pid = os.getpid()
        self.has_pair_features = "feat_flat" in self._index
        if self.has_pair_features:
            self._feat_mean = self._index["pair_feature_mean"].float()
            self._feat_std = self._index["pair_feature_std"].float().clamp(min=1e-6)
            # Caught at construction rather than mid-epoch: an index built before the CA-CA
            # channels were dropped carries stats for a wider feature vector.
            if self._feat_mean.numel() != N_PAIR_FEATURES:
                raise ValueError(
                    f"{self.index_path} stores standardisation stats for "
                    f"{self._feat_mean.numel()} pair features but this code defines "
                    f"{N_PAIR_FEATURES} ({', '.join(PAIR_FEATURE_NAMES)}). Rebuild the index with "
                    f"precompute_synthetic_topology_index.py."
                )
        else:
            # An index built before the featurization still drives the contact-only mode: the
            # shape is unchanged, the structural channels read as zero, and standardisation is
            # the identity. The other modes need a rebuilt index to be meaningful.
            self._feat_mean = torch.zeros(N_PAIR_FEATURES)
            self._feat_std = torch.ones(N_PAIR_FEATURES)
        if self.stats_override_path and os.path.exists(self.stats_override_path):
            import json as _json
            meta = (
                _json.load(open(self.stats_override_path))
                if self.stats_override_path.endswith(".json")
                else torch.load(self.stats_override_path, map_location="cpu", weights_only=False, mmap=True)
            )
            self._feat_mean = torch.as_tensor(meta["pair_feature_mean"], dtype=torch.float32)
            self._feat_std = torch.as_tensor(meta["pair_feature_std"], dtype=torch.float32).clamp(min=1e-6)
            if self.elem_features and "elem_feature_mean" in meta:
                self._elem_mean = float(meta["elem_feature_mean"])
                self._elem_std = max(float(meta["elem_feature_std"]), 1e-6)
        if self.chain_alias_path and self._alias_map is None and os.path.exists(self.chain_alias_path):
            alias = {}
            with open(self.chain_alias_path) as fh:
                head = fh.readline().rstrip("\n").split("\t")
                il = head.index("label_id")
                ia = head.index("auth_id")
                for line in fh:
                    f = line.rstrip("\n").split("\t")
                    if len(f) > max(il, ia) and f[ia]:
                        alias[f[il]] = f[ia]
            self._alias_map = alias
        if (
            self.native_pack_path
            and self._pack_idx is None
            and os.path.exists(self.native_pack_path)
            and os.path.exists(self.native_pack_path + ".idx.npz")
        ):
            z = np.load(self.native_pack_path + ".idx.npz", allow_pickle=True)
            self._pack_idx = {
                str(s): (int(o), int(l)) for s, o, l in zip(z["stems"], z["offsets"], z["lengths"])
            }
            self._pack_fh = open(self.native_pack_path, "rb")
            self._pack_mm = mmap.mmap(self._pack_fh.fileno(), 0, access=mmap.ACCESS_READ)

    def _template_res_tensors_for(
        self, t_row: int, target_T: int, augment: bool
    ) -> Dict[str, torch.Tensor]:
        """Return template residue-level tensors (coords, mask, aatype, residue_idx) for mpnn_chunk9 mode."""
        idx = self._index
        cap_res = max(target_T * self.chunk_size, 1)
        x4 = None
        m4 = None
        aatype = None
        res_idx = None

        if "tmpl_atom4_flat" in idx and "tmpl_res_offset" in idx:
            a, b = int(idx["tmpl_res_offset"][t_row]), int(idx["tmpl_res_offset"][t_row + 1])
            if b > a:
                x4 = idx["tmpl_atom4_flat"][a:b].float().clone()
                m4 = idx["tmpl_mask_flat"][a:b].float().clone()
                aatype = idx["tmpl_aatype_flat"][a:b].long().clone()
                if "tmpl_res_idx_flat" in idx:
                    res_idx = idx["tmpl_res_idx_flat"][a:b].long().clone()
                else:
                    res_idx = torch.arange(b - a, dtype=torch.long)

        if x4 is None:
            row_id = str(idx["ids"][t_row]) if t_row < len(idx["ids"]) else ""
            if "@" in row_id and "#" in row_id and self.template_pool_dir:
                stem, rest = row_id.split("@", 1)
                k = int(rest.split("#", 1)[1])
                auth_stem = self._alias_map.get(stem, stem) if self._alias_map is not None else stem
                npz_path = os.path.join(
                    self.template_pool_dir,
                    f"shard{zlib.crc32(auth_stem.encode()) % 1000:04d}",
                    f"{auth_stem}.npz",
                )
                if os.path.exists(npz_path):
                    z = np.load(npz_path)
                    amask = torch.from_numpy(z["atom_mask"].astype(bool))
                    L_t = int(amask.shape[0])
                    full = torch.zeros(L_t, 37, 3, dtype=torch.float32)
                    full[amask] = torch.from_numpy(z["coords"][k]).float()
                    x4 = full[:, list(MPNN_ATOM4_INDICES), :]
                    m4 = amask[:, list(MPNN_ATOM4_INDICES)].all(dim=-1).float()
                    if "aatype" in z:
                        aatype = torch.from_numpy(np.asarray(z["aatype"], dtype=np.int64)).clamp(0, 20)
                    else:
                        aatype = torch.full((L_t,), TEMPLATE_SEQ_PAD_TOKEN, dtype=torch.long)
                    if "residue_index" in z:
                        r_idx = torch.from_numpy(np.asarray(z["residue_index"], dtype=np.int64))
                        res_idx = r_idx - r_idx[0] if r_idx.numel() > 0 else torch.zeros(0, dtype=torch.long)
                    else:
                        res_idx = torch.arange(L_t, dtype=torch.long)
            elif self._pack_idx is not None and row_id in self._pack_idx:
                off, ln = self._pack_idx[row_id]
                g = torch.load(io.BytesIO(self._pack_mm[off : off + ln]), map_location="cpu", weights_only=False)
                coords = getattr(g, "coords", None)
                cmask = getattr(g, "coord_mask", None)
                if coords is not None and cmask is not None:
                    L_t = int(coords.shape[0])
                    # Native pack stores ATOM_NUMBERING order where N=0, CA=1, C=2, O=3
                    x4 = coords[:, [0, 1, 2, 3], :].float().clone()
                    m4 = (cmask[:, [0, 1, 2, 3]].float() > 0.5).all(dim=-1).float()
                    rt = getattr(g, "residue_type", None)
                    if rt is not None:
                        aatype = torch.as_tensor(rt, dtype=torch.long).clamp(0, 20).clone()
                    else:
                        aatype = torch.full((L_t,), TEMPLATE_SEQ_PAD_TOKEN, dtype=torch.long)
                    res_idx = torch.arange(L_t, dtype=torch.long)

        if x4 is None or x4.shape[0] == 0:
            x4 = torch.zeros((cap_res, 4, 3), dtype=torch.float32)
            m4 = torch.zeros((cap_res,), dtype=torch.float32)
            aatype = torch.full((cap_res,), TEMPLATE_SEQ_MASK_TOKEN, dtype=torch.long)
            res_idx = torch.arange(cap_res, dtype=torch.long)
        else:
            x4 = x4[:cap_res]
            m4 = m4[:cap_res]
            aatype = aatype[:cap_res]
            res_idx = res_idx[:cap_res]
            # 25% i.i.d. per-residue template sequence identity masking during training;
            # coordinate features (x4, m4) are never masked (user directive 2026-11-07).
            if augment and self.template_seq_mask_prob > 0.0 and aatype.numel() > 0:
                seq_masked = torch.rand(aatype.shape, generator=self._generator) < self.template_seq_mask_prob
                aatype = torch.where(
                    seq_masked,
                    torch.full_like(aatype, TEMPLATE_SEQ_MASK_TOKEN),
                    aatype,
                )

        return {
            "template_backbone_coords": x4,
            "template_backbone_mask": m4,
            "template_aatype": aatype,
            "template_residue_idx": res_idx,
        }

    def _runs_for(self, row: int):
        idx = self._index
        a, b = int(idx["runs_offset"][row]), int(idx["runs_offset"][row + 1])
        if b <= a:
            return []
        return [(int(t), int(n)) for t, n in idx["runs_flat"][a:b].tolist()]

    def _he_contact_for(self, row: int) -> torch.Tensor:
        idx = self._index
        a, b = int(idx["he_offset"][row]), int(idx["he_offset"][row + 1])
        size = int(idx["he_size"][row])
        if size <= 0 or b <= a:
            return torch.zeros(0, 0)
        return idx["he_flat"][a:b].reshape(size, size).float()

    def _he_structural_for(self, row: int, size: int) -> torch.Tensor:
        """The [T, T, len(STRUCTURAL_PAIR_FEATURES)] channels only the index can supply."""
        idx = self._index
        n_struct = len(STRUCTURAL_PAIR_FEATURES)
        if not self.has_pair_features or size <= 0:
            return torch.zeros(size, size, n_struct)
        a, b = int(idx["feat_offset"][row]), int(idx["feat_offset"][row + 1])
        # A width mismatch means the index was built with a DIFFERENT feature set (the CA-CA
        # distance channels were dropped 2026-09-10). Returning zeros here would train the model on
        # silently blank structural features, so fail instead and name the rebuild.
        if b - a != size * size * n_struct:
            stored = (b - a) / max(size * size, 1)
            raise ValueError(
                f"index row {row} stores {stored:g} structural channels per element pair but this "
                f"code expects {n_struct} ({', '.join(STRUCTURAL_PAIR_FEATURES)}). The index at "
                f"{self.index_path} predates the feature-set change -- rebuild it with "
                f"precompute_synthetic_topology_index.py."
            )
        return idx["feat_flat"][a:b].reshape(size, size, n_struct).float()

    def _pair_features(
        self, contact: torch.Tensor, structural: torch.Tensor, runs, keep
    ) -> torch.Tensor:
        """Assemble and standardise the [T, T, N_PAIR_FEATURES] reference the model consumes.

        Circuit topology and the sequence gap are rebuilt here rather than read from the index:
        both must describe the reference AS THE MODEL SEES IT, i.e. after truncation to the
        helix/strand cap and after length augmentation.
        """
        circuit = circuit_topology_features(contact)
        gap = sse_sequence_gap(runs, keep)
        feat = torch.cat(
            [contact[..., None], structural, circuit, gap[..., None]], dim=-1
        )
        return (feat - self._feat_mean) / self._feat_std

    def _pick_template(self, row: int) -> int:
        """A same-cluster chain with a different sequence, or the query itself as fallback.

        Synthetic mode: a template row of the query's own group with TM inside ``tm_range``; -1
        when there is none (the caller decides what that means -- never the query itself).
        """
        idx = self._index
        cl = int(idx["cluster_of"][row])
        lo, hi = int(idx["members_offset"][cl]), int(idx["members_offset"][cl + 1])
        members = idx["members_flat"][lo:hi]
        if self.reference_source == "synthetic":
            if members.numel() == 0:
                return -1
            tm = idx["row_tm"][members.long()].float()
            cand = members[(tm >= self.tm_range[0]) & (tm <= self.tm_range[1])]
            if cand.numel() == 0:
                return -1
            j = int(torch.randint(cand.numel(), (1,), generator=self._generator))
            return int(cand[j])
        if members.numel() <= 1:
            return row
        own = idx["seq_hash"][row]
        cand = members[idx["seq_hash"][members.long()] != own]
        if cand.numel() == 0:
            return row
        j = int(torch.randint(cand.numel(), (1,), generator=self._generator))
        return int(cand[j])

    @staticmethod
    def _runs_to_dssp(runs) -> torch.Tensor:
        if not runs:
            return torch.zeros(0, dtype=torch.long)
        parts = [torch.full((int(n),), int(t), dtype=torch.long) for t, n in runs if int(n) > 0]
        return torch.cat(parts, dim=0) if parts else torch.zeros(0, dtype=torch.long)

    def _project_runs_and_features(
        self,
        old_runs,
        dssp_new: torch.Tensor,
        he_contact: torch.Tensor,
        structural: torch.Tensor,
    ):
        """Project stored element-level (he_contact, structural) from ``old_runs`` onto ``dssp_new`` runs.

        Returns ``(new_runs, new_contact, new_structural, old_to_new_elem, new_elem_of_res)``.
        When ``dssp_new`` yields identical runs to ``old_runs``, returns all inputs unchanged in O(1).
        """
        new_runs = dssp_to_runs(dssp_new, min_len=self.alphabet.min_len)
        old_keep = [i for i, (t, _) in enumerate(old_runs) if t in self.element_types]
        new_keep = [i for i, (t, _) in enumerate(new_runs) if t in self.element_types]
        T_old, T_new = len(old_keep), len(new_keep)
        L_t = int(dssp_new.numel())

        new_spans = runs_to_spans(new_runs)
        new_elem_of_res = torch.full((L_t,), ALIGN_NONE, dtype=torch.long)
        for a, ia in enumerate(new_keep):
            s, e = new_spans[ia]
            new_elem_of_res[s:e] = a

        if new_runs == old_runs:
            return old_runs, he_contact, structural, torch.arange(T_old, dtype=torch.long), new_elem_of_res

        old_spans = runs_to_spans(old_runs)
        old_elem_of_res = torch.full((L_t,), ALIGN_NONE, dtype=torch.long)
        old_type_of_elem = []
        for e_old, ia in enumerate(old_keep):
            s, e = old_spans[ia]
            old_elem_of_res[s:e] = e_old
            old_type_of_elem.append(int(old_runs[ia][0]))

        old_to_new_elem = torch.full((T_old,), ALIGN_NONE, dtype=torch.long)
        for e_old, ia in enumerate(old_keep):
            s, e = old_spans[ia]
            sub_new = new_elem_of_res[s:e]
            valid = sub_new[sub_new >= 0]
            if valid.numel() > 0:
                vals, counts = torch.unique(valid, return_counts=True)
                best_new = int(vals[torch.argmax(counts)].item())
                if int(new_runs[new_keep[best_new]][0]) == old_type_of_elem[e_old]:
                    old_to_new_elem[e_old] = best_new

        n_struct = len(STRUCTURAL_PAIR_FEATURES)
        if T_new == 0 or T_old == 0 or he_contact.numel() == 0:
            return (
                new_runs,
                torch.zeros(T_new, T_new, dtype=torch.float32),
                torch.zeros(T_new, T_new, n_struct, dtype=torch.float32),
                old_to_new_elem,
                new_elem_of_res,
            )

        W = torch.zeros(T_new, T_old, dtype=torch.float32)
        for a, ia in enumerate(new_keep):
            s, e = new_spans[ia]
            t_a = int(new_runs[ia][0])
            sub_old = old_elem_of_res[s:e]
            for e_old in torch.unique(sub_old[sub_old >= 0]).tolist():
                if old_type_of_elem[e_old] == t_a:
                    W[a, e_old] = float((sub_old == e_old).sum().item())
            if W[a].sum() == 0:
                for e_old in torch.unique(sub_old[sub_old >= 0]).tolist():
                    W[a, e_old] = float((sub_old == e_old).sum().item())

        row_sum = W.sum(dim=-1, keepdim=True)
        has_overlap = (row_sum.squeeze(-1) > 0)
        W_norm = W / row_sum.clamp(min=1.0)
        M = (W > 0).float()

        new_contact = ((M @ he_contact.float() @ M.T) > 0).float()
        new_structural = torch.einsum("ai,ijk,bj->abk", W_norm, structural.float(), W_norm)

        diag_idx = torch.arange(T_new)
        diag_he = torch.tensor(
            [int(new_runs[ia][0]) in (DSSP_HELIX, DSSP_STRAND) for ia in new_keep],
            dtype=torch.bool,
        ) & has_overlap
        if float(he_contact.diagonal().max().item()) > 0.5:
            new_contact[diag_idx[has_overlap], diag_idx[has_overlap]] = 1.0
        if n_struct >= 2:
            new_structural[diag_idx, diag_idx, 0] = 0.0
            new_structural[diag_idx[diag_he], diag_idx[diag_he], 1] = 1.0

        return new_runs, new_contact, new_structural, old_to_new_elem, new_elem_of_res

    def _template_res_ss(self, row: int) -> torch.Tensor:
        """Per-residue SSE label of an index row, from its stored DSSP runs: 1 loop, 2 helix, 3 strand, 0 = no label (gap)."""
        if str(self._index.get("dssp_def", "h_bond")) == "mpnn_chunk9":
            raise ValueError("this index stores chunk runs, not DSSP runs: chunk_ss_target has no per-residue labels")
        runs = self._runs_for(row)
        types = torch.tensor([t for t, _ in runs], dtype=torch.long)
        lengths = torch.tensor([n for _, n in runs], dtype=torch.long)
        return torch.repeat_interleave(types, lengths) + 1  # DSSP_GAP is -1, so a gap residue lands on 0

    def _chunk_ss_rows(self, res_ss: Optional[torch.Tensor], masked: torch.Tensor, runs) -> torch.Tensor:
        """[n_chunks, chunk_size] targets of the masked chunks (res_ss labels), 0 = no loss: unmasked chunk, residue past the
        chain end, or no labels requested."""
        n_chunks = int(masked.numel())
        rows = torch.zeros(n_chunks * self.chunk_size, dtype=torch.long)
        if res_ss is not None and n_chunks:
            if int(res_ss.numel()) != sum(n for _, n in runs):
                raise ValueError(f"{int(res_ss.numel())} residue labels for chunk runs covering {sum(n for _, n in runs)} residues")
            n = min(int(res_ss.numel()), rows.numel())
            rows[:n] = res_ss[:n]
        rows = rows.view(n_chunks, self.chunk_size)
        return torch.where(masked[:, None], rows, torch.zeros_like(rows))

    def _resolve_row_reference_inputs(self, t_row: int):
        """Return ``(runs, he_contact, structural, old_to_new_elem, new_elem_of_res)`` for ``t_row``,
        applying ``self.dssp_def`` when it differs from the index's stored DSSP definition."""
        idx = self._index
        runs = self._runs_for(t_row)
        he_contact = self._he_contact_for(t_row)
        structural = self._he_structural_for(t_row, he_contact.shape[0])
        if not runs or self.reference_mode == "mpnn_chunk9" or self.dssp_def == "h_bond":
            return runs, he_contact, structural, None, None
        idx_dssp_def = str(idx.get("dssp_def", "h_bond"))
        if idx_dssp_def == self.dssp_def:
            return runs, he_contact, structural, None, None

        if "ca_flat" in idx and "ca_offset" in idx:
            ca_a, ca_b = int(idx["ca_offset"][t_row]), int(idx["ca_offset"][t_row + 1])
            if ca_b > ca_a:
                t_ca = idx["ca_flat"][ca_a:ca_b].float()
                L_t = int(t_ca.shape[0])
                dssp_new = compute_tmalign_dssp(
                    t_ca[None],
                    torch.ones(1, L_t, dtype=torch.bool),
                    smooth=(self.dssp_def == "tmalign_smooth"),
                )[0]
                return self._project_runs_and_features(runs, dssp_new, he_contact, structural)

        if self.dssp_def == "tmalign_smooth":
            dssp_old = self._runs_to_dssp(runs)
            if dssp_old.numel() > 0:
                dssp_new = smooth_tmalign_dssp(dssp_old[None])[0]
                return self._project_runs_and_features(runs, dssp_new, he_contact, structural)

        return runs, he_contact, structural, None, None

    def _align_for(
        self,
        t_row: int,
        length: int,
        n_he: int,
        old_to_new_elem: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Per-query-residue reference element index (into the helix/strand axis, before the cap)
        or ALIGN_NONE, from the index's USalign ground truth. All-NONE when the index has none or
        the stored vector was built for a different chain length."""
        idx = self._index
        if "align_offset" not in idx:
            return torch.full((length,), ALIGN_NONE, dtype=torch.long)
        a, b = int(idx["align_offset"][t_row]), int(idx["align_offset"][t_row + 1])
        if b - a != length:
            if b > a:
                logger.warning(
                    f"[topology] alignment vector for row {t_row} has length {b - a}, query has {length} "
                    "-- alignment target dropped for this sample"
                )
            return torch.full((length,), ALIGN_NONE, dtype=torch.long)
        align = idx["align_flat"][a:b].long()
        if old_to_new_elem is not None and old_to_new_elem.numel() > 0:
            valid = (align >= 0) & (align < old_to_new_elem.numel())
            mapped = torch.full_like(align, ALIGN_NONE)
            mapped[valid] = old_to_new_elem[align[valid]]
            align = mapped
        # elements beyond the helix/strand cap were never shown to the model
        return torch.where(align < n_he, align, torch.full_like(align, ALIGN_NONE))

    def assemble_reference(
        self,
        runs,
        he_contact: torch.Tensor,
        structural: torch.Tensor,
        length: int,
        augment: bool = False,
        res_ss: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """The topology_* tensors the model consumes, from raw run/contact/structural inputs.

        Public because the same assembly has to serve a reference read off a structure file (see
        ``utils/topology_from_structure``) as serves one read out of the index: it carries the
        truncation caps, the alphabet and the standardisation constants, and a second
        implementation of any of those would silently drift from what the model was trained on.

        ``augment=False`` skips the length perturbation AND consumes no RNG, which is what both
        the ground-truth (self-reference) path and the structure-file path need: they must
        describe their input exactly, and they run outside the dataloader where drawing from
        ``self._generator`` would be meaningless.
        """
        # The standardisation constants and the caps both live behind the lazy load, and an
        # external caller has no reason to know that.
        self._ensure_loaded()
        keep = [i for i, (t, _) in enumerate(runs) if t in self.element_types]
        if he_contact.shape[0] != len(keep) and DSSP_LOOP in self.element_types and he_contact.numel():
            # T8: never the silent zero fallback below -- an element-set mismatch would hand the model an empty 2D reference
            raise ValueError(f"element contacts are {tuple(he_contact.shape)} but the runs give {len(keep)} elements")
        if he_contact.shape[0] != len(keep):
            he_contact = torch.zeros(len(keep), len(keep))
            structural = torch.zeros(len(keep), len(keep), len(STRUCTURAL_PAIR_FEATURES))

        length_aug = self.mutate_prob > 0.0 and self.sigma_frac > 0.0
        if self.reference_mode == "sse" and augment and (length_aug or self.type_mutate_prob > 0.0):
            runs = perturb_runs(
                runs,
                self.sigma_frac,
                self.mutate_prob if length_aug else 0.0,
                self._generator,
                min_len=self.alphabet.min_len,
                type_mutate_prob=self.type_mutate_prob,
            )
            # a type flip only swaps helix <-> strand, so `keep` and every per-element tensor
            # (contacts, structural features, alignment target) stay aligned with the runs

        # The 1D token axis carries exactly the runs the alphabet encodes: with the default
        # 3-type alphabet that is every run; with a helix+strand alphabet the loops are gone and
        # the positions must be filtered the same way or tokens and positions would misalign.
        tok_keep = [
            i for i, (t, n) in enumerate(runs) if t in self.alphabet.types and n >= self.alphabet.min_len
        ]
        tokens = torch.tensor([self.alphabet.token(*runs[i]) for i in tok_keep], dtype=torch.long)
        pos_all = element_positions(runs, target_len=length)
        # Un-rescaled midpoints: each element's own-chain residue index, origin 0, exactly like
        # the query's own indexing. A model that LEFT-ALIGNS query and reference (rather than
        # stretching the reference onto the query length) needs these, not the rescaled ones.
        pos_raw_all = element_positions(runs, target_len=None)
        pos = pos_all[tok_keep] if len(tok_keep) else torch.zeros(0, dtype=torch.float32)
        pos_raw = pos_raw_all[tok_keep] if len(tok_keep) else torch.zeros(0, dtype=torch.float32)
        he_tokens = torch.tensor(
            [self.alphabet.token(*runs[i]) for i in keep], dtype=torch.long
        )
        he_pos = pos_all[keep] if len(keep) else torch.zeros(0, dtype=torch.float32)

        he_pos_raw = pos_raw_all[keep] if len(keep) else torch.zeros(0, dtype=torch.float32)
        tokens = tokens[: self.max_topology_len]
        pos = pos[: self.max_topology_len]
        pos_raw = pos_raw[: self.max_topology_len]
        k = min(len(keep), self.max_topology_he_len)
        he_tokens, he_pos = he_tokens[:k], he_pos[:k]
        he_pos_raw = he_pos_raw[:k]
        he_contact = he_contact[:k, :k]
        he_feat = self._pair_features(he_contact, structural[:k, :k], runs, keep[:k])
        elem_feat = ((element_lengths(runs, keep[:k]) - self._elem_mean) / self._elem_std)[:, None]

        # Token masking (BERT-style, token identity only; positions and pair features stay): the
        # pre-mask token is the target for the masked-token loss, 0 (= PAD) where not masked.
        # In mpnn_chunk9 mode (user 2026-10-28, answer 3d), random chunk token masking is kept
        # without MLM loss (he_target stays all 0).
        he_target = torch.zeros_like(he_tokens)
        masked = torch.zeros(he_tokens.shape, dtype=torch.bool)
        if augment and self.token_mask_prob > 0.0 and he_tokens.numel():
            masked = torch.rand(he_tokens.shape, generator=self._generator) < self.token_mask_prob
            if self.reference_mode == "sse" and self.alphabet.single_token_types:
                single = torch.tensor([self.alphabet.token(t, 1) for t in self.alphabet.single_token_types])
                masked = masked & ~torch.isin(he_tokens, single)
            if self.reference_mode == "sse":
                he_target = torch.where(masked, he_tokens, he_target)
            he_tokens = torch.where(masked, torch.full_like(he_tokens, MASK_TOKEN), he_tokens)
            if self.elem_features:  # T8 (user 2026-10-10): hide a masked element's length, else it gives the length slot away
                elem_feat = torch.where(masked[:, None], torch.zeros_like(elem_feat), elem_feat)

        out = {
            "topology_tokens": tokens if tokens.numel() else torch.full((1,), MASK_TOKEN, dtype=torch.long),
            "topology_pos": pos if pos.numel() else torch.zeros(1, dtype=torch.float32),
            "topology_he_tokens": (
                he_tokens if he_tokens.numel() else torch.full((1,), MASK_TOKEN, dtype=torch.long)
            ),
            "topology_he_pos": he_pos if he_pos.numel() else torch.zeros(1, dtype=torch.float32),
            "topology_pos_raw": pos_raw if pos_raw.numel() else torch.zeros(1, dtype=torch.float32),
            "topology_he_pos_raw": (
                he_pos_raw if he_pos_raw.numel() else torch.zeros(1, dtype=torch.float32)
            ),
            "topology_he_contact": he_contact if he_contact.numel() else torch.zeros(1, 1),
            "topology_he_feat": he_feat if he_feat.numel() else torch.zeros(1, 1, N_PAIR_FEATURES),
            "topology_he_tokens_target": (
                he_target if he_target.numel() else torch.zeros(1, dtype=torch.long)
            ),
        }
        if self.elem_features:
            out["topology_he_elem_feat"] = elem_feat if elem_feat.numel() else torch.zeros(1, 1)
        if self.reference_mode == "mpnn_chunk9":
            rows = self._chunk_ss_rows(res_ss, masked, runs)
            out["topology_chunk_ss_target"] = rows if rows.numel() else torch.zeros(1, self.chunk_size, dtype=torch.long)
        return out

    def _build_reference(self, t_row: int, length: int, augment: bool) -> Dict[str, torch.Tensor]:
        """``assemble_reference`` fed from index row ``t_row``."""
        runs, he_contact, structural, old_to_new, new_elem_of_res = self._resolve_row_reference_inputs(t_row)
        self._last_old_to_new_elem = old_to_new
        self._last_new_elem_of_res = new_elem_of_res
        res_ss = self._template_res_ss(t_row) if self.chunk_ss_target else None
        out = self.assemble_reference(runs, he_contact, structural, length, augment, res_ss=res_ss)
        if self.reference_mode == "mpnn_chunk9":
            target_T = int(out["topology_he_tokens"].numel())
            out.update(self._template_res_tensors_for(t_row, target_T=target_T, augment=augment))
            if not self.use_template_seq:  # the SSE-token reference carries no sequence: hide it on every path, validation included
                out["template_aatype"] = torch.full_like(out["template_aatype"], TEMPLATE_SEQ_MASK_TOKEN)
        return out

    def self_reference(self, stem: str, length: int) -> Optional[Dict[str, torch.Tensor]]:
        """The chain's OWN topology, unaugmented and never dropped.

        Used by validation sampling to condition on the correct answer, which measures whether the
        model can realise a topology it is given. Returns None for a chain the index does not
        cover, so the caller can fall back rather than condition on something invented.
        """
        self._ensure_loaded()
        row = self._id_to_row.get(stem)
        if row is None:
            return None
        return self._build_reference(row, length, augment=False)

    def nonself_reference(self, stem: str, length: int, seed: Optional[int] = None):
        """A RETRIEVED same-cluster, different-sequence topology. The realistic task.

        ⭐ Counterpart to self_reference for the validation SAMPLING path. self_reference conditions
        on the correct answer, so the headline
        `validation_sampling/contact_precision_at_L_*` is a CEILING, not a measurement: every one of
        the fixed validation chains gets its own topology. This returns a genuine template instead,
        which is what a test-time user actually has.

        Returns (features, reference_stem). reference_stem is returned rather than logged internally
        so the caller can record WHICH template was used -- without it the number cannot be
        stratified by reference quality afterwards, which is the whole point of measuring it.

        ⛔ Returns None when the chain has no different-sequence mate, rather than silently falling
        back to self. A silent fallback would put ceiling samples back into the arm that exists to
        exclude them, and the arm would quietly measure the thing it was built to avoid.

        seed makes the draw reproducible across sweep points, so a step-count sweep compares the
        SAME (query, reference) pairs at every step count instead of re-rolling the template and
        confounding the comparison.
        """
        self._ensure_loaded()
        row = self._id_to_row.get(stem)
        if row is None:
            return None
        if seed is not None:
            gen_saved, self._generator = self._generator, torch.Generator().manual_seed(
                (seed + row) % (2**63)
            )
        try:
            t_row = self._pick_template(row)
        finally:
            if seed is not None:
                self._generator = gen_saved
        if t_row < 0 or t_row == row or not self._runs_for(t_row):
            return None
        return self._build_reference(t_row, length, augment=False), str(self._index["ids"][t_row])

    def masked_reference(self, stem: str, length: int, seed: int = 0,
                         seqres_idx: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """This model's TRAINING-TIME no-reference case (``_set_empty``), served as a validation
        reference for the unconditional ("mask") arm.

        ⭐ A dropped reference in training is a variable-length, fully masked reference of
        ``drop_ref_len_range`` elements spread over the query -- never a single MASK token. Sampling
        with no topology keys feeds ONE MASK token at position 0 instead (contact_map_tri's None
        path), which is the OLD model's convention, so a floor measured that way is out of this
        model's training distribution (user 2026-09-22). Built by ``_set_empty`` itself so the two
        cannot drift apart; seeded per (seed, stem) so every pass draws the same element count.
        ``seqres_idx``: the query's rebased SEQRES positions, required when placeholder_span == "seqres".
        """
        g = Data()
        if self.placeholder_span == "seqres":
            if seqres_idx is None:
                raise ValueError("placeholder_span='seqres' needs the query's seqres_idx")
            g.residue_seqres_idx = seqres_idx
        saved = self._generator
        self._generator = torch.Generator().manual_seed((seed + zlib.crc32(stem.encode())) % (2**63))
        try:
            self._set_empty(g, L=int(length))
        finally:
            self._generator = saved
        keys = ["topology_tokens", "topology_pos", "topology_pos_raw", "topology_he_tokens",
                "topology_he_pos", "topology_he_pos_raw", "topology_he_contact", "topology_he_feat"]
        if self.elem_features:
            keys.append("topology_he_elem_feat")
        if self.reference_mode == "mpnn_chunk9":
            keys.extend([
                "template_backbone_coords",
                "template_backbone_mask",
                "template_aatype",
                "template_residue_idx",
            ])
        return {k: getattr(g, k) for k in keys}

    def forward(self, graph: Data) -> Data:
        self._ensure_loaded()
        L = int(graph.coords.shape[0])
        stem = str(getattr(graph, "protein_id", getattr(graph, "id", "")))
        row = self._id_to_row.get(stem)

        drop = float(torch.rand(1, generator=self._generator)) < self.drop_prob
        synthetic = self.reference_source == "synthetic"
        # ⛔ Synthetic mode resolves the template BEFORE honouring the drop, so
        # topology_missing_ref reports the index's COVERAGE rather than coverage-after-dropout.
        # Resolving it only on the kept branch scaled the reported rate by (1 - drop_prob): a hole
        # in 1 chain of 100 read as 0.75 of 100, and a real coverage regression could hide inside
        # the dropout. Cluster mode stays on the original path so the ctrl/ot_fgw arms keep their
        # RNG stream and stay comparable across the A/B.
        syn_row = self._pick_template(row) if (synthetic and row is not None) else None
        missing = synthetic and (
            row is None or syn_row is None or syn_row < 0 or not self._runs_for(syn_row)
        )
        if row is None or drop:
            graph.topology_ref_id = MASK_REF_ID
            if missing:
                return self._set_empty(graph, L=L, missing=True, stem=stem)
            return self._set_empty(graph, L=L)

        if synthetic:
            if missing:
                graph.topology_ref_id = MASK_REF_ID
                return self._set_empty(graph, L=L, missing=True, stem=stem)
            t_row = syn_row
            graph.topology_ref_id = str(self._index["ids"][t_row])
            feats = self._build_reference(t_row, L, augment=True)
            for key, value in feats.items():
                setattr(graph, key, value)
            n_he = int(feats["topology_he_tokens"].numel())
            graph.ref_align_target = self._align_for(
                t_row, L, n_he, old_to_new_elem=getattr(self, "_last_old_to_new_elem", None)
            )
            graph.topology_missing_ref = torch.zeros(1, dtype=torch.long)
            return graph

        t_row = self._pick_template(row)  # cluster: `row` itself when no valid template
        # ⭐ require_nonself: for a validation arm that measures the REALISTIC task (thread a
        # template that is not the answer). Without it, self-fallback silently hands back the
        # query's own topology and the metric becomes a ceiling rather than a measurement.
        if self.require_nonself and t_row == row:
            graph.topology_ref_id = MASK_REF_ID
            return self._set_empty(graph, L=L)
        if t_row == row and not self.self_fallback:
            graph.topology_ref_id = MASK_REF_ID
            return self._set_empty(graph, L=L)
        if not self._runs_for(t_row):
            t_row = row
        if self.require_nonself and t_row == row:
            graph.topology_ref_id = MASK_REF_ID
            return self._set_empty(graph, L=L)

        # ⛔ Set on EVERY exit path, not just this one. dense_padded_collate INTERSECTS keys across
        # the samples in a batch, so a key present on only some samples is silently DROPPED from the
        # batch entirely -- it would not misalign, it would vanish, and the stratification would
        # come back empty with no error.
        graph.topology_ref_id = str(self._index["ids"][t_row])
        feats = self._build_reference(t_row, L, augment=True)
        for key, value in feats.items():
            setattr(graph, key, value)
        # cluster mode carries no alignment ground truth unless the index was built with one
        graph.ref_align_target = self._align_for(
            t_row,
            L,
            int(feats["topology_he_tokens"].numel()),
            old_to_new_elem=getattr(self, "_last_old_to_new_elem", None),
        )
        graph.topology_missing_ref = torch.zeros(1, dtype=torch.long)
        return graph

    def _set_empty(self, graph: Data, L: Optional[int] = None, missing: bool = False,
                   stem: str = "") -> Data:
        """The no-reference case: a variable-length, FULLY MASKED reference.

        Every token is MASK, but the element count and positions are real, so the model gets a
        SCRATCH PAD it can write into through the MLM head rather than a single dead token (user
        2026-09-10). The count is drawn uniformly from ``drop_ref_len_range`` and the midpoints are
        spread evenly across the query, which is what real references do: measured over 1,500
        served references, the last element's midpoint sits at 0.966 x L (p5 0.840, p95 1.009).

        ⛔ The length is drawn INDEPENDENTLY of this chain, never from a real template of it. A
        template is a partial-diffusion variant of the query's OWN native, so its element count and
        positions correlate with the query's true topology -- reusing them here would leak that
        topology into the branch that is supposed to be unconditioned, which is exactly what
        classifier-free guidance must not have.

        ⛔ No MLM targets are emitted (all zero), so the SSE MLM loss is DISABLED for these samples:
        the trainer selects on ``m_tgt > 1`` and real tokens start at 2. Predicting the tokens of a
        reference that was never shown would be learning the dataset's reference distribution.

        ``missing=True`` is the synthetic-mode failure the run is NOT supposed to hit (a chain with
        no template in range): it is logged loudly per occurrence and flagged on the graph so the
        trainer can report its rate -- silence here would hide a data-coverage bug as "training".
        """
        if L is None:
            L = int(graph.coords.shape[0])
        span = L
        if self.placeholder_span == "seqres":  # T8b: the query's SEQRES span [0, last - first + 1)
            if getattr(graph, "residue_seqres_idx", None) is None:
                raise SeqresIndexError("placeholder_span='seqres' needs graph.residue_seqres_idx (SeqresIndexTransform)")
            q = graph.residue_seqres_idx
            span = int(q[-1] - q[0]) + 1
        if self.reference_mode == "mpnn_chunk9":
            # User 2026-10-28 (answer 3d): fixed-length learned mask embedding (ceil(span / 9) chunks).
            n_el = (max(span, 1) + self.chunk_size - 1) // self.chunk_size
        else:
            lo, hi = self.drop_ref_len_range
            if hi >= lo >= 1:
                n_el = int(torch.randint(int(lo), int(hi) + 1, (1,), generator=self._generator))
            else:
                n_el = 1
        n_el = max(1, min(n_el, self.max_topology_he_len))
        # Midpoints of n_el equal slices of the query: (i + 0.5) * span / n_el.
        pos = (torch.arange(n_el, dtype=torch.float32) + 0.5) * (float(span) / max(n_el, 1))
        if missing:
            logger.warning(
                f"[topology] NO synthetic reference for {stem!r} (TM range {self.tm_range}) -- "
                "falling back to UNCONDITIONAL. This is not expected; check template coverage."
            )
        n_tok = max(1, min(n_el, self.max_topology_len))
        graph.topology_tokens = torch.full((n_tok,), MASK_TOKEN, dtype=torch.long)
        graph.topology_pos = pos[:n_tok].clone()
        graph.topology_pos_raw = pos[:n_tok].clone()
        graph.topology_he_tokens = torch.full((n_el,), MASK_TOKEN, dtype=torch.long)
        graph.topology_he_pos = pos.clone()
        graph.topology_he_pos_raw = pos.clone()
        graph.topology_he_contact = torch.zeros(n_el, n_el)
        graph.topology_he_feat = torch.zeros(n_el, n_el, N_PAIR_FEATURES)
        if self.elem_features:
            graph.topology_he_elem_feat = torch.zeros(n_el, 1)
        # All zero on purpose: 0 is PAD, and the trainer's `sel = m_tgt > 1` therefore selects
        # nothing, so no MLM loss is taken on a reference the model was never shown.
        graph.topology_he_tokens_target = torch.zeros(n_el, dtype=torch.long)
        if self.reference_mode == "mpnn_chunk9":
            graph.topology_chunk_ss_target = torch.zeros(n_el, self.chunk_size, dtype=torch.long)
            n_res_empty = max(1, n_el * self.chunk_size)
            graph.template_backbone_coords = torch.zeros((n_res_empty, 4, 3), dtype=torch.float32)
            graph.template_backbone_mask = torch.zeros((n_res_empty,), dtype=torch.float32)
            graph.template_aatype = torch.full((n_res_empty,), TEMPLATE_SEQ_MASK_TOKEN, dtype=torch.long)
            graph.template_residue_idx = torch.arange(n_res_empty, dtype=torch.long)
        graph.ref_align_target = torch.full((L,), ALIGN_NONE, dtype=torch.long)
        graph.topology_missing_ref = torch.tensor([1 if missing else 0], dtype=torch.long)
        return graph

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(source={self.reference_source}, tm_range={self.tm_range}, "
            f"max_topology_len={self.max_topology_len}, sigma_frac={self.sigma_frac}, "
            f"mutate_prob={self.mutate_prob}, type_mutate_prob={self.type_mutate_prob}, "
            f"token_mask_prob={self.token_mask_prob}, drop_prob={self.drop_prob}, "
            f"drop_ref_len_range={self.drop_ref_len_range}, "
            f"vocab={self.alphabet.vocab_size})"
        )
