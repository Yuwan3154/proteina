# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.

import gc
import os
import pickle
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional

import lightning as L
import torch
from loguru import logger
from torch_geometric import transforms as T
from torch_geometric.data import Dataset
from torch_geometric.loader import DataLoader

from proteinfoundation.utils import io_audit
from proteinfoundation.datasets.epoch_batch_plan import EpochBatchPlanSampler
from proteinfoundation.utils.cluster_utils import ClusterSampler, CATBalancedSampler, CATUniformSampler
from proteinfoundation.utils.dense_padding_data_loader import DensePaddingDataLoader


def _gc_freeze_worker_init(worker_id: int) -> None:
    # Host-RAM CoW leak mitigation (pytorch#13246): freeze the objects this worker
    # inherited via fork into a permanent GC generation, so periodic GC traversal never
    # writes to their headers -- which would copy-on-write the big dataset/transform
    # dicts (TEDLabel 656k, DomainCrop spans, file_names, sampler state) into each worker
    # and grow host RAM unboundedly across iterations.
    gc.freeze()
    io_audit.install(f"dlworker{worker_id}")


class BaseLightningDataModule(L.LightningDataModule, ABC):
    """Base class for all datamodules"""

    def __init__(
        self,
        batch_padding: bool = True,
        sampling_mode: Literal["random", "cluster-random", "cluster-reps", "cath-balanced", "cat-pair"] = "random",
        transforms: Optional[List[Callable]] = None,
        pre_transforms: Optional[List[Callable]] = None,
        pre_filters: Optional[List[Callable]] = None,
        batch_size: int = 32,
        num_workers: int = 32,
        pin_memory: bool = False,
        prefetch_factor: int = 2,
        cath_code_dir: Optional[str] = None,
        multilabel_mode: Literal["sample", "average", "sum", "transformer"] = "sample",
        cath_dedupe_codes: bool = True,
        cluster_sampler_v2: bool = True,
        cluster_sampler_seed: int = 0,
        chain_to_cat_path: Optional[str] = None,
        cat_cluster_draw: Literal["random", "largest", "inverse_freq"] = "largest",
        cath_balanced_member_mode: Literal["cluster-random", "cluster-reps"] = "cluster-random",
        nocat_bucket: bool = True,
        nocat_bucket_draws: int = 1,
        nocat_bucket_full_coverage: bool = False,
        nocat_bucket_subsample_size: Optional[int] = None,
        nocat_bucket_inverse_freq: bool = False,
        nocat_bucket_inverse_freq_ratio: float = 1.0,
        cath_balanced_sharpness_power: float = 1.0,
        cath_balanced_member_tracking: bool = False,
        cath_balanced_emit_topology: bool = False,
        eligible_ids_file: Optional[str] = None,
        val_shard_across_ranks: bool = True,
        epoch_batch_plan: bool = False,
        epoch_batch_plan_len_edges: Optional[List[int]] = None,
    ):
        """Initialising the base data module class.

        Args:
            batch_padding (bool, optional): Whether batches should be padded to a dense representation
                with the length being either a pre-specified max length or the maximum length of the
                sample in the batch (base PyTorch batch) or whether a sparse representation should be
                used (PyG batch). Defaults to True (base PyTorch batch).
            sampling_mode (Literal["random", "cluster-random", "cluster-reps"], optional): How the data should be
                sampled from the dataset later on:
                - "random": Select a random sequence and ignore clusters.
                - "cluster-random": Select a random sequence from each cluster. Keep all samples for each cluster.
                - "cluster-reps": Select the cluster representative from each cluster. Only keep the representative for each cluster.
                  Defaults to "random".
            transforms (List[Callable]): List of transforms applied to each example.
            pre_transforms (List[Callable]): List of transforms applied to each example before processing.
            pre_filters (List[Callable]): List of filters applied to each example before processing.
            batch_size (int, optional): Batch size used for dataloaders. Defaults to 32.
            num_workers (int, optional): Number of workers used for dataloading. Defaults to 32.
            pin_memory (bool, optional): Whether memory should be pinned. Defaults to False.
            prefetch_factor (int, optional): Number of batches to prefetch. Defaults to 2.
            cath_code_dir (str, optional): Directory containing cath_label_mapping.pt for CATH
                index conversion. When set with fold_cond, enables cath_code_indices in batches.
            multilabel_mode (str, optional): How to aggregate multiple CATH labels per sample.
                One of "sample", "average", "sum", "transformer". Defaults to "sample".
        """
        super().__init__()
        self.batch_padding = batch_padding
        self.sampling_mode = sampling_mode
        self.cath_code_dir = cath_code_dir
        self.multilabel_mode = multilabel_mode
        self.cath_dedupe_codes = cath_dedupe_codes
        self.transform = (
            self._compose_transforms(transforms) if transforms is not None else None
        )
        self.pre_transform = (
            self._compose_transforms(pre_transforms)
            if pre_transforms is not None
            else None
        )
        self.pre_filter = (
            self._compose_filters(pre_filters) if pre_filters is not None else None
        )
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.prefetch_factor = prefetch_factor
        self.train_ds = None
        self.val_ds = None
        self.test_ds = None
        self.clusterid_to_seqid_mappings = None  # for cluster sampling
        self.cluster_sampler_v2 = cluster_sampler_v2
        self.cluster_sampler_seed = cluster_sampler_seed
        self.chain_to_cat_path = chain_to_cat_path
        self.cat_cluster_draw = cat_cluster_draw
        self.cath_balanced_member_mode = cath_balanced_member_mode
        self.nocat_bucket = nocat_bucket
        self.nocat_bucket_draws = nocat_bucket_draws
        self.nocat_bucket_full_coverage = nocat_bucket_full_coverage
        self.nocat_bucket_subsample_size = nocat_bucket_subsample_size
        self.nocat_bucket_inverse_freq = nocat_bucket_inverse_freq
        self.nocat_bucket_inverse_freq_ratio = nocat_bucket_inverse_freq_ratio
        self.cath_balanced_sharpness_power = cath_balanced_sharpness_power
        self.cath_balanced_member_tracking = cath_balanced_member_tracking
        self.cath_balanced_emit_topology = cath_balanced_emit_topology
        # Restrict cluster draws to these chain ids (one per line), e.g. chains that have a
        # synthetic topology reference; clusters left with no eligible member are dropped.
        self.eligible_ids_file = eligible_ids_file
        # False: every DDP rank validates on the full single-device val sequence, so a 2-GPU run
        # scores the same structures as a 1-GPU run at the same global step (c2c, 2026-09-27).
        self.val_shard_across_ranks = val_shard_across_ranks
        # Train loader as an epoch batch plan (user 2026-10-10): one member per cluster drawn at epoch start, batches of
        # similar length, plan + consumed batches in the checkpoint (epoch_batch_plan.py)
        self.epoch_batch_plan = epoch_batch_plan
        self.epoch_batch_plan_len_edges = epoch_batch_plan_len_edges
        self._train_plan_sampler: Optional[EpochBatchPlanSampler] = None
        self._train_plan_restore: Optional[Dict[str, Any]] = None
        self._chain_to_cat = None  # lazy cache for cath-balanced sampling
        # Last-built samplers kept on the datamodule so on_{train,validation}_epoch_start
        # can call set_epoch even on Lightning versions that don't auto-propagate.
        self._train_cluster_sampler: Optional[ClusterSampler] = None
        self._val_cluster_sampler: Optional[ClusterSampler] = None
        # Restored via load_state_dict (Lightning calls this before dataloaders are built on
        # resume) -- fed into the samplers' *_sample_counts_init at construction time. All
        # three are plain dicts keyed by cluster/chain name (see cluster_utils.py).
        self._train_nocat_sample_counts_restore: Optional[Dict[str, int]] = None
        self._val_nocat_sample_counts_restore: Optional[Dict[str, int]] = None
        self._train_cat_cluster_sample_counts_restore: Optional[Dict[str, int]] = None
        self._val_cat_cluster_sample_counts_restore: Optional[Dict[str, int]] = None
        self._train_member_sample_counts_restore: Optional[Dict[str, int]] = None
        self._val_member_sample_counts_restore: Optional[Dict[str, int]] = None

    def setup(self, stage: Optional[str] = None):
        if stage == "fit" or stage is None:
            self.train_ds = self.train_dataset()
        elif stage == "validation":
            self.val_ds = self.val_dataset()
        elif stage == "test":
            self.test_ds = self.test_dataset()

    def state_dict(self) -> Dict[str, Any]:
        """Lightning calls this on checkpoint save; persists whichever of the three
        inverse-frequency sample-count histories (no-CAT cluster, CAT cluster, member) are
        currently enabled -- empty/no-op keys omitted otherwise."""
        out = {}
        for prefix, sampler in (("train", self._train_cluster_sampler),
                                ("val", self._val_cluster_sampler)):
            # Only CATBalancedSampler keeps inverse-frequency counts. A plain ClusterSampler
            # (sampling_mode: cluster-random) has no state_dict at all, and calling it
            # unconditionally made EVERY checkpoint save raise AttributeError -- invisible until
            # a run's checkpoint cadence was short enough to actually reach a save.
            state = getattr(sampler, "state_dict", None)
            if state is None:
                continue
            state = state()
            for key in ("nocat_sample_counts", "cat_cluster_sample_counts", "member_sample_counts"):
                if key in state:
                    out[f"{prefix}_{key}"] = state[key]
        if self._train_plan_sampler is not None:
            # `processed` = batches whose training_step has run, incl. the one whose on_train_batch_end saves this
            # checkpoint (measured, scratchpad/test_epoch_batch_plan_resume.py); equal on every rank by construction
            done = self.trainer.fit_loop.epoch_loop.batch_progress.current.processed
            plan = self._train_plan_sampler.state_dict(consumed=done)
            plan["accumulate_grad_batches"] = int(self.trainer.accumulate_grad_batches)
            assert plan["epoch"] == self.trainer.current_epoch, (plan["epoch"], self.trainer.current_epoch)
            out["train_epoch_plan"] = plan
        return out

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Lightning calls this on checkpoint resume, BEFORE dataloaders/samplers are built
        (via restore_datamodule -> _restore_modules_and_callbacks, ahead of fit_loop.setup_data).
        Stash the restored counts; train_dataloader/val_dataloader thread them into the fresh
        sampler's *_sample_counts_init constructor args."""
        self._train_nocat_sample_counts_restore = state_dict.get("train_nocat_sample_counts")
        self._val_nocat_sample_counts_restore = state_dict.get("val_nocat_sample_counts")
        self._train_cat_cluster_sample_counts_restore = state_dict.get("train_cat_cluster_sample_counts")
        self._val_cat_cluster_sample_counts_restore = state_dict.get("val_cat_cluster_sample_counts")
        self._train_member_sample_counts_restore = state_dict.get("train_member_sample_counts")
        self._train_plan_restore = state_dict.get("train_epoch_plan")
        self._val_member_sample_counts_restore = state_dict.get("val_member_sample_counts")

    def _compose_transforms(self, transforms: Iterable[Callable]) -> T.Compose:
        try:
            return T.Compose(list(transforms.values()))
        except Exception:
            return T.Compose(transforms)

    def _compose_filters(self, filters: Iterable[Callable]) -> T.ComposeFilters:
        try:
            return T.ComposeFilters(list(filters.values()))
        except Exception:
            return T.ComposeFilters(filters)

    @abstractmethod
    def _get_dataset(self, split: str) -> Dataset:
        """Creates a dataset given a split.

        Args:
            split (str): Split for which to get the dataset, with options "train", "val" or "test"

        Returns:
            Dataset: Dataset created for the respective split
        """
        ...

    def train_dataset(self) -> Dataset:
        return self._get_dataset("train")

    def val_dataset(self) -> Dataset:
        return self._get_dataset("val")

    def test_dataset(self) -> Dataset:
        return self._get_dataset("test")

    def _get_chain_to_cat(self) -> Dict[str, List[str]]:
        """Lazily load and cache the chain->[CAT] mapping for CAT-balanced sampling."""
        if self._chain_to_cat is None:
            if self.chain_to_cat_path is None:
                raise ValueError(
                    "sampling_mode='cath-balanced' requires chain_to_cat_path to be set"
                )
            with open(self.chain_to_cat_path, "rb") as fh:
                self._chain_to_cat = pickle.load(fh)
            logger.info(
                f"Loaded chain_to_cat mapping: {len(self._chain_to_cat)} chains from {self.chain_to_cat_path}"
            )
        return self._chain_to_cat

    def _restrict_to_eligible(self, mapping: Dict[str, List[str]], strict: bool = True) -> Dict[str, List[str]]:
        """Keep only eligible members in every cluster and drop clusters left empty.

        strict=False (val/test): a split with NO eligible member keeps its original mapping with a
        warning instead of raising, so a tiny smoke index does not abort validation.

        Used with synthetic topology references: a chain without a template must never be drawn
        (the transform's fallback is unconditional and logged as an error), so the per-cluster
        draw is restricted to templated members. The cluster count shrinks accordingly; the
        dropped clusters are reported so the coverage gap is visible in the log, not hidden.
        """
        with open(self.eligible_ids_file) as fh:
            eligible = {line.strip() for line in fh if line.strip()}
        out = {}
        n_members_before = sum(len(v) for v in mapping.values())
        for cl, seqs in mapping.items():
            kept = [s for s in seqs if s in eligible]
            if kept:
                out[cl] = kept
        n_members_after = sum(len(v) for v in out.values())
        logger.info(
            f"eligible_ids_file={self.eligible_ids_file}: {len(eligible)} eligible ids; clusters "
            f"{len(mapping)} -> {len(out)} ({len(mapping) - len(out)} dropped, no eligible member); "
            f"members {n_members_before} -> {n_members_after}"
        )
        if not out:
            if strict:
                raise ValueError("eligible_ids_file left no cluster with an eligible member")
            logger.warning("eligible_ids_file left no eligible member in this split; keeping it unrestricted")
            return mapping
        return out

    def _get_dataloader(
        self,
        dataset: Dataset,
        shuffle: bool = False,
        clusterid_to_seqid_mapping: Dict[str, List[str]] = None,
        nocat_sample_counts_init: Optional[Dict[str, int]] = None,
        cat_cluster_sample_counts_init: Optional[Dict[str, int]] = None,
        member_sample_counts_init: Optional[Dict[str, int]] = None,
        shard: bool = True,
    ) -> DataLoader:
        """Returns the dataloader for the corresponding dataset.

        Args:
            dataset (Dataset): PyG dataset for which the dataloader will be created.
            shuffle (bool, optional): Whether the dataloader should be shuffled. Defaults to False. False when cluster_id mapping is given.
            clusterid_to_seqid_mapping (Dict[str, List[str]], optional): Maps cluster ids to sequence ids. Defaults to None.

        Returns:
            DataLoader: Dataloader to be used by model.
        """
        if self.sampling_mode is None:
            raise ValueError(
                "Sampling mode not set, should be one of 'random', 'cluster-random' or 'cluster-reps'"
            )
        assert shard or self.sampling_mode in ("cluster-random", "cluster-reps", "cat-pair"), \
            f"shard=False is implemented for ClusterSampler and CATUniformSampler only, not sampling_mode={self.sampling_mode}"
        if self.sampling_mode == "cat-pair":
            sampler = self._make_cat_pair_sampler(dataset, shard)
            shuffle = False
        elif clusterid_to_seqid_mapping and self.sampling_mode == "cath-balanced":
            sampler = CATBalancedSampler(
                dataset=dataset,
                clusterid_to_seqid_mapping=clusterid_to_seqid_mapping,
                chain_to_cat=self._get_chain_to_cat(),
                cat_cluster_draw=self.cat_cluster_draw,
                member_mode=self.cath_balanced_member_mode,
                nocat_bucket=self.nocat_bucket,
                nocat_bucket_draws=self.nocat_bucket_draws,
                nocat_bucket_full_coverage=self.nocat_bucket_full_coverage,
                nocat_bucket_subsample_size=self.nocat_bucket_subsample_size,
                nocat_bucket_inverse_freq=self.nocat_bucket_inverse_freq,
                nocat_bucket_inverse_freq_ratio=self.nocat_bucket_inverse_freq_ratio,
                nocat_sample_counts_init=nocat_sample_counts_init,
                sharpness_power=self.cath_balanced_sharpness_power,
                member_tracking=self.cath_balanced_member_tracking,
                cat_cluster_sample_counts_init=cat_cluster_sample_counts_init,
                member_sample_counts_init=member_sample_counts_init,
                seed=self.cluster_sampler_seed,
                v2=self.cluster_sampler_v2,
                emit_topology=self.cath_balanced_emit_topology,
            )
            shuffle = False
        elif clusterid_to_seqid_mapping and self.sampling_mode != "random":
            if self.eligible_ids_file:
                clusterid_to_seqid_mapping = self._restrict_to_eligible(
                    clusterid_to_seqid_mapping, strict=dataset is self.train_ds)
            sampler = ClusterSampler(
                dataset=dataset,
                clusterid_to_seqid_mapping=clusterid_to_seqid_mapping,
                sampling_mode=self.sampling_mode,
                seed=self.cluster_sampler_seed,
                v2=self.cluster_sampler_v2,
                shard=shard,
            )
            shuffle = False
        elif self.sampling_mode == "random":
            # Trainer is configured with use_distributed_sampler=False (see train.py)
            # because our ClusterSampler shards across ranks internally. For the
            # random-split path we still need a DistributedSampler under DDP, so
            # construct one manually here to preserve per-rank disjointness.
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                from torch.utils.data.distributed import DistributedSampler
                sampler = DistributedSampler(dataset, shuffle=shuffle)
                shuffle = False
            else:
                sampler = None
                shuffle = shuffle
        else:
            raise ValueError(
                f"Sampling mode is {self.sampling_mode}, but clusterid_to_seqid_mapping is {clusterid_to_seqid_mapping}"
            )

        dataloader_class = DensePaddingDataLoader if self.batch_padding else DataLoader

        # In overfit mode with few samples, don't drop the last incomplete batch
        drop_last = True
        if hasattr(self, 'overfit_pdb_chains') and self.overfit_pdb_chains is not None:
            drop_last = False

        # timeout (seconds): if a DataLoader worker hangs (e.g. on a
        # corrupted file or NFS stall), raise instead of blocking forever.
        # 300 s is generous enough for even very slow I/O.
        # DATALOADER_TIMEOUT_S overrides it: both tris died together on a shared-storage stall (2026-10-02/04).
        dl_timeout = int(os.environ.get("DATALOADER_TIMEOUT_S", "300")) if self.num_workers > 0 else 0

        # For DATA_LOADING_DEBUG: set rank and debug on dataset so workers log per rank/worker.
        # When running distributed, enable verbose logging by default so we can see which
        # rank/worker/sample is stuck; set DATA_LOADING_DEBUG=0 to disable.
        rank_for_logging = (
            torch.distributed.get_rank()
            if torch.distributed.is_initialized()
            else 0
        )
        default_debug = "1" if torch.distributed.is_initialized() else "0"
        debug_data_loading = os.environ.get("DATA_LOADING_DEBUG", default_debug) == "1"
        if debug_data_loading and rank_for_logging == 0:
            logger.info(
                "Data-load debug: per-rank, per-worker data load and collate logging "
                "enabled (set DATA_LOADING_DEBUG=0 to disable). Log prefix [R{rank} W{worker_id}]."
            )
        if hasattr(dataset, "_rank_for_logging"):
            dataset._rank_for_logging = rank_for_logging
        if hasattr(dataset, "_debug_data_loading"):
            dataset._debug_data_loading = debug_data_loading

        kwargs = dict(
            batch_size=self.batch_size,
            sampler=sampler,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            drop_last=drop_last,
            prefetch_factor=self.prefetch_factor,
            timeout=dl_timeout,
        )
        if self.num_workers > 0:
            # Fork workers ONCE (no per-epoch re-accumulation) + gc.freeze() their
            # inherited objects -- the two cheap CoW-leak mitigations (pytorch#13246).
            kwargs["persistent_workers"] = True
            kwargs["worker_init_fn"] = _gc_freeze_worker_init
        if self.epoch_batch_plan and dataset is self.train_ds:
            kwargs.update(batch_size=1, sampler=None, shuffle=False, drop_last=False,
                          batch_sampler=self._make_plan_sampler(dataset, clusterid_to_seqid_mapping, sampler))
        if dataloader_class is DensePaddingDataLoader:
            kwargs["rank_for_logging"] = rank_for_logging
            kwargs["debug_data_loading"] = debug_data_loading
            if getattr(self, "cath_code_dir", None) is not None:
                kwargs["cath_code_dir"] = self.cath_code_dir
                kwargs["multilabel_mode"] = getattr(
                    self, "multilabel_mode", "sample"
                )
                kwargs["cath_dedupe_codes"] = getattr(
                    self, "cath_dedupe_codes", True
                )

        return dataloader_class(dataset, **kwargs)

    def train_dataloader(self) -> DataLoader:
        if self.train_ds is None:
            self.train_ds = self.train_dataset()
        clusterid_to_seqid_mapping = (
            self.clusterid_to_seqid_mappings["train"]
            if self.clusterid_to_seqid_mappings
            else None
        )
        shuffle = True
        train_dl = self._get_dataloader(
            dataset=self.train_ds,
            shuffle=shuffle,
            clusterid_to_seqid_mapping=clusterid_to_seqid_mapping,
            nocat_sample_counts_init=self._train_nocat_sample_counts_restore,
            cat_cluster_sample_counts_init=self._train_cat_cluster_sample_counts_restore,
            member_sample_counts_init=self._train_member_sample_counts_restore,
        )
        if isinstance(getattr(train_dl, "sampler", None), (ClusterSampler, CATBalancedSampler, CATUniformSampler)):
            self._train_cluster_sampler = train_dl.sampler
        if isinstance(getattr(train_dl, "batch_sampler", None), EpochBatchPlanSampler):
            self._train_plan_sampler = train_dl.batch_sampler
        return train_dl

    def on_train_epoch_start(self) -> None:
        """Belt-and-braces set_epoch: Lightning normally propagates this via
        ``_set_sampler_epoch`` for any sampler that exposes ``set_epoch``, but we
        forward it here too so the seeded generator is correct even on Lightning
        versions that skip non-DistributedSampler instances."""
        sampler = self._train_cluster_sampler
        if sampler is not None and hasattr(self, "trainer") and self.trainer is not None:
            sampler.set_epoch(int(self.trainer.current_epoch))

    def _make_plan_sampler(self, dataset, clusterid_to_seqid_mapping, cluster_sampler) -> EpochBatchPlanSampler:
        """Epoch batch plan over the same clusters (eligible-restricted) and seq-id -> index map the ClusterSampler
        built for this dataset; lengths from the subclass's _dataset_lengths."""
        cat_pair = self.sampling_mode == "cat-pair"
        assert cat_pair or (self.sampling_mode == "cluster-random" and isinstance(cluster_sampler, ClusterSampler)), \
            f"epoch_batch_plan needs sampling_mode cluster-random or cat-pair, got {self.sampling_mode}"
        assert self.epoch_batch_plan_len_edges, "epoch_batch_plan needs epoch_batch_plan_len_edges"
        assert not getattr(getattr(self, "trainer", None), "reload_dataloaders_every_n_epochs", 0), \
            "epoch_batch_plan: a reloaded loader would re-apply the stale restore"
        if cat_pair:  # the CAT plays the cluster: one member per CAT per epoch
            members = self._cat_plan_members(dataset)
        else:
            idx = cluster_sampler.sequence_id_to_idx
            members = [[idx[s] for s in seqs] for seqs in cluster_sampler.clusterid_to_seqid_mapping.values()]
        dist = torch.distributed.is_available() and torch.distributed.is_initialized()
        rank, world = (torch.distributed.get_rank(), torch.distributed.get_world_size()) if dist else (0, 1)
        # kept (not cleared): configure_optimizers builds one loader for len() before Lightning builds the real one
        def position():
            tr = self.trainer
            return int(tr.current_epoch), int(tr.fit_loop.epoch_loop.batch_progress.current.processed)

        restore_arg = self._train_plan_restore
        tr = getattr(self, "trainer", None)
        el = getattr(getattr(tr, "fit_loop", None), "epoch_loop", None) if tr is not None else None
        loops_restored = bool(el is not None and getattr(el, "restarting", False))
        if restore_arg is not None:
            r = dict(restore_arg)
            old_world = len(r["plan"])
            if old_world != world and loops_restored:
                old_processed = int(el.batch_progress.current.processed)
                optim_cur = int(el.automatic_optimization.optim_progress.optimizer.step.current.completed)
                accum_new = max(1, int(getattr(tr, "accumulate_grad_batches", 1) or 1))
                accum_old = r.get("accumulate_grad_batches")
                if accum_old is None and (world * accum_new) % old_world == 0:
                    cand = (world * accum_new) // old_world
                    if cand >= 1 and optim_cur * cand <= old_processed < (optim_cur + 1) * cand:
                        accum_old = cand
                if accum_old is not None and int(accum_old) >= 1:
                    accum_old = int(accum_old)
                    stepped_old = optim_cur * accum_old
                    if 0 <= old_processed - stepped_old < accum_old and old_processed < len(r["plan"][0]):
                        r["_stepped_consumed"] = stepped_old
            restore_arg = r

        sampler = EpochBatchPlanSampler(
            members,
            self._dataset_lengths(dataset),
            self.batch_size,
            self.epoch_batch_plan_len_edges,
            self.cluster_sampler_seed,
            rank,
            world,
            restore=restore_arg,
            position_fn=position,
        )

        if restore_arg is not None:
            old_world = len(restore_arg["plan"])
            if old_world == world:
                logger.info(
                    f"[epoch_batch_plan] resuming epoch {restore_arg['epoch']} after {restore_arg['consumed']} "
                    f"of this rank's batches (Lightning's 'dataloader is not resumable' warning does not apply: the plan resumes)"
                )
            elif loops_restored:
                new_c = int(sampler.synced_consumed)
                in_batch_end = el.batch_progress.current.processed > el.batch_progress.current.completed
                el.batch_progress.current.ready = new_c
                el.batch_progress.current.started = new_c
                el.batch_progress.current.processed = new_c
                el.batch_progress.current.completed = max(0, new_c - (1 if in_batch_end else 0))
                el.batch_progress.is_last_batch = new_c >= sampler.n_per_rank
                vcb_new = getattr(tr, "val_check_interval", None)
                if (
                    isinstance(vcb_new, int)
                    and vcb_new > 0
                    and getattr(tr, "check_val_every_n_epoch", None) is None
                    and el.batch_progress.total.ready > 0
                ):
                    old_total = int(el.batch_progress.total.processed)
                    accum_new = max(1, int(getattr(tr, "accumulate_grad_batches", 1) or 1))
                    accum_old = restore_arg.get("accumulate_grad_batches")
                    if accum_old is None and (world * accum_new) % old_world == 0:
                        accum_old = (world * accum_new) // old_world
                    if accum_old and int(accum_old) >= 1 and vcb_new % accum_new == 0:
                        val_every_steps = vcb_new // accum_new
                        vcb_old = val_every_steps * int(accum_old)
                        steps_since_val = (old_total % vcb_old) // int(accum_old)
                        total_in_batch_end = el.batch_progress.total.processed > el.batch_progress.total.completed
                        aligned_total = (old_total // vcb_new) * vcb_new + steps_since_val * accum_new
                        if aligned_total == 0 and old_total >= vcb_old:
                            aligned_total = vcb_new
                        el.batch_progress.total.ready = aligned_total
                        el.batch_progress.total.started = aligned_total
                        el.batch_progress.total.processed = aligned_total
                        el.batch_progress.total.completed = max(0, aligned_total - (1 if total_in_batch_end else 0))
                logger.info(
                    f"[epoch_batch_plan] resharded saved epoch {restore_arg['epoch']} plan from world={old_world} "
                    f"(consumed={restore_arg['consumed']}, stepped={restore_arg.get('_stepped_consumed', restore_arg['consumed'])}) "
                    f"-> world={world} (synced_consumed={new_c}/{sampler.n_per_rank}, remaining={sampler.n_per_rank - new_c}/rank)"
                )
        return sampler

    def _make_cat_pair_sampler(self, dataset, shard: bool):
        raise NotImplementedError(f"{type(self).__name__} does not provide a cat-pair sampler")

    def _cat_plan_members(self, dataset) -> List[List[int]]:
        raise NotImplementedError(f"{type(self).__name__} does not provide CAT members for epoch_batch_plan")

    def _dataset_lengths(self, dataset) -> List[int]:
        """Residue count of every dataset index (used to group batches by length)."""
        raise NotImplementedError(f"{type(self).__name__} does not provide lengths for epoch_batch_plan")

    def val_dataloader(self) -> DataLoader:
        if self.val_ds is None:
            self.val_ds = self.val_dataset()
        clusterid_to_seqid_mapping = (
            self.clusterid_to_seqid_mappings["val"]
            if self.clusterid_to_seqid_mappings
            else None
        )
        shuffle = False
        logger.info(f"Length of validation set: {len(self.val_ds)}")
        val_dl = self._get_dataloader(
            dataset=self.val_ds,
            shuffle=shuffle,
            clusterid_to_seqid_mapping=clusterid_to_seqid_mapping,
            nocat_sample_counts_init=self._val_nocat_sample_counts_restore,
            cat_cluster_sample_counts_init=self._val_cat_cluster_sample_counts_restore,
            member_sample_counts_init=self._val_member_sample_counts_restore,
            shard=self.val_shard_across_ranks,
        )
        if isinstance(getattr(val_dl, "sampler", None), (ClusterSampler, CATBalancedSampler, CATUniformSampler)):
            self._val_cluster_sampler = val_dl.sampler
        return val_dl

    def on_validation_epoch_start(self) -> None:
        """Rotate the val ClusterSampler across val passes.

        Each validation epoch uses a different generator seed so cluster *order*
        and per-cluster *member* both differ pass-to-pass. We seed by the global
        training step rather than current_epoch — Lightning's val_check_interval
        often fires multiple times per training epoch, and current_epoch wouldn't
        advance between those calls (so the same val ordering would repeat).
        """
        sampler = self._val_cluster_sampler
        if sampler is not None and hasattr(self, "trainer") and self.trainer is not None:
            sampler.set_epoch(int(self.trainer.global_step))

    def test_dataloader(self) -> DataLoader:
        if self.test_ds is None:
            self.test_ds = self.test_dataset()
        clusterid_to_seqid_mapping = (
            self.clusterid_to_seqid_mappings["test"]
            if self.clusterid_to_seqid_mappings
            else None
        )
        shuffle = False
        test_dl = self._get_dataloader(
            dataset=self.test_ds,
            shuffle=shuffle,
            clusterid_to_seqid_mapping=clusterid_to_seqid_mapping,
        )
        return test_dl