"""Masked-chunk secondary-structure task of the mpnn_chunk9 reference: the pair-grid state of each masked 9-residue chunk token is
decoded into per-residue loop / helix / strand logits, the chunk-token counterpart of the SSE-element masked-token loss."""
from typing import Tuple

import torch
import torch.nn.functional as F

N_SS_CLASSES = 3  # loop, helix, strand: the DSSP_LOOP, DSSP_HELIX, DSSP_STRAND order


def chunk_ss_loss(logits: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cross-entropy over the residues of the masked chunks.

    logits [B, T, chunk_size, 3]; target [B, T, chunk_size] long, 1 + class (1 loop, 2 helix, 3 strand) on a loss residue and
    0 (no loss) or -1 (collation padding) elsewhere. Returns (loss, n_residues, n_correct, classes of the loss residues).
    A batch without loss residues returns a zero-scaled touch of the logits, which keeps the head in the autograd graph so DDP
    does not abort on unused parameters.
    """
    target = target[:, : logits.shape[1]].long()
    sel = target > 0
    n_res = sel.sum()
    if int(n_res) == 0:
        return 0.0 * logits.sum(), n_res, torch.zeros((), device=logits.device), target[sel]
    classes = target[sel] - 1
    picked = logits[sel]
    loss = F.cross_entropy(picked, classes)
    correct = (picked.argmax(-1) == classes).float().sum()
    return loss, n_res, correct, classes
