"""CAT-regime loader tests. The logic tests run anywhere; the integration test needs the SuperCloud toy inputs
(T2CAT_TOY_DIR: units.tsv + a natives tree + fill inputs; T2CAT_USALIGN: the USalign binary; pydssp) and skips otherwise."""
import inspect
import json
import os
import stat
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from proteinfoundation.datasets import cat_unit_store as cus
from proteinfoundation.datasets.cat_pair_data import CATPairLightningDataModule, CATPairReferenceTransform, CATUnitDataset, query_positions
from proteinfoundation.datasets.sse_topology import N_PAIR_FEATURES, PAIR_FEATURE_NAMES, STRUCTURAL_PAIR_FEATURES, dssp_to_runs
from proteinfoundation.datasets.transforms import ChainBreakPerResidueTransform, ContactMapTransform, DSSPTargetTransform
from proteinfoundation.nn.chunk_ss import chunk_ss_loss
from proteinfoundation.nn.contact_map_tri_v2 import ContactMapTriV2
from proteinfoundation.nn.mpnn_topology_encoder import TEMPLATE_SEQ_MASK_TOKEN
from proteinfoundation.utils.cluster_utils import CATUniformSampler
from proteinfoundation.utils.dssp_utils import compute_tmalign_dssp
from proteinfoundation.utils.precompute_cat_pair_index import entry_rows, merge_rows


def test_query_positions_keep_gaps_and_repair_insertions():
    rn = torch.tensor([10, 11, 15, 15, 16, 14, 20])  # gap 11->15, insertion code (15, 15), reset (16 -> 14)
    assert query_positions(rn).tolist() == [0, 1, 5, 6, 7, 8, 10]
    assert query_positions(torch.tensor([7, 8, 9])).tolist() == [0, 1, 2]
    assert query_positions(torch.tensor([3])).tolist() == [0]


def test_seg_roundtrip():
    pos = np.array([3, 4, 5, 9, 10, 20])
    seg = cus.positions_to_seg(pos)
    assert seg == "3-6;9-11;20-21"
    assert cus.seg_positions(seg).tolist() == pos.tolist()
    assert cus.positions_to_seg(np.arange(7)) == "0-7"


def _toy_store(root, with_cbits):
    rng = np.random.default_rng(0)
    entries, ents = [], []
    for k, n in enumerate([5, 7, 4]):
        entries.append(dict(aatype=rng.integers(0, 20, n), resnum=np.arange(n) + 10, mask=rng.random((n, 37)) > 0.3, coords=rng.normal(size=(n, 37, 3))))
        ents.append(dict(entry_id=f"e{k}", kind="cath", src_unit=f"e{k}", n_res=n, shard=0, row=k))
    cus.write_shard(os.path.join(root, "shards", "s0000"), entries)
    pd.DataFrame(ents).to_csv(os.path.join(root, "entries.tsv"), sep="\t", index=False)
    pd.DataFrame(dict(member_id=["e0@1.1.1", "e1@1.1.1", "e2@1.1.1"], entry_id=["e0", "e1", "e2"], cat="1.1.1", split="train", role="query", seg=["0-5", "0-7", "0-4"])).to_csv(os.path.join(root, "members.tsv"), sep="\t", index=False)
    return entries


def test_store_roundtrip(tmp_path):
    entries = _toy_store(str(tmp_path), False)
    st = cus.UnitStore(str(tmp_path))
    for k, e in enumerate(entries):
        got = st.entry(f"e{k}")
        assert np.array_equal(got["aatype"], e["aatype"]) and np.array_equal(got["mask"], e["mask"])
        assert np.allclose(got["coords"], e["coords"].astype(np.float32))
    from proteinfoundation.utils.precompute_cat_pair_index import write_cbits
    maps = {f"e{k}": (np.random.default_rng(k).random((n, n)) > 0.5) for k, n in enumerate([5, 7, 4])}
    write_cbits(st, {k: np.packbits(v.reshape(-1)) for k, v in maps.items()})
    st = cus.UnitStore(str(tmp_path))
    for k, v in maps.items():
        assert np.array_equal(st.contact_map(k) > 0.5, v)


def test_sampler_one_per_cat_and_sharding():
    by_cat = [[0, 1, 2], [3], [4, 5], [6, 7, 8, 9]]
    s = CATUniformSampler(by_cat, seed=3, shard=False)
    e0 = list(s)
    assert len(e0) == 4 and sorted(next(c for c, m in enumerate(by_cat) if x in m) for x in e0) == [0, 1, 2, 3]
    assert list(CATUniformSampler(by_cat, seed=3, shard=False)) == e0
    s.set_epoch(1)
    e1 = list(s)
    assert len(e1) == 4
    assert sorted(next(c for c, m in enumerate(by_cat) if x in m) for x in e1) == [0, 1, 2, 3]
    seen = set()
    for ep in range(30):
        s.set_epoch(ep)
        seen.add(tuple(list(s)))
    assert len(seen) > 1, 'the draw never changes across epochs'
    fixed = CATUniformSampler(by_cat, seed=3, shard=False, fixed=True)
    first = list(fixed)
    for ep in range(1, 30):
        fixed.set_epoch(ep)
        assert list(fixed) == first, "a fixed (validation) sampler must ignore set_epoch"
    assert first == e0, "fixed=True must equal the epoch-0 draw of the rotating sampler"
    full = []
    for rank in range(3):
        s = CATUniformSampler(by_cat, seed=3, shard=True)
        s._world = lambda r=rank: (r, 3)
        out = list(s)
        assert len(out) == len(s) == 2
        full += out
    assert set(full) >= set(e0)  # padded by repeating the head: every drawn member is served


TOY = os.environ.get("T2CAT_TOY_DIR")
USALIGN = os.environ.get("T2CAT_USALIGN")


needs_toy = pytest.mark.skipif(not (TOY and USALIGN), reason="needs the SuperCloud toy inputs (T2CAT_TOY_DIR, T2CAT_USALIGN)")
TR_KW = dict(dssp_def="h_bond", drop_prob=0.0, mutate_prob=0.0, type_mutate_prob=0.0, token_mask_prob=0.0, sse_types=[0, 1, 2], single_token_types=[0],
             element_types=[0, 1, 2], elem_features=True, max_topology_len=128, max_topology_he_len=96)


@pytest.fixture(scope="module")
def toy():
    """Store + index of the toy CATs, built with CB-8 contacts in place of Frame2ConFind (the GPU model is not needed to test the loader)."""
    from proteinfoundation.utils.precompute_cat_pair_index import entry_rows, merge_rows
    from proteinfoundation.utils.precompute_synthetic_topology_index import cb8_contacts

    meta = json.load(open(os.path.join(TOY, "meta.json")))
    store = cus.UnitStore(os.path.join(TOY, "store"))
    by_entry = {e: g for e, g in store.members.groupby("entry_id")}
    rows, cbits, skips = {}, {}, []
    for eid in store.entries.entry_id:
        e = store.entry(eid)
        f, m = torch.from_numpy(np.array(e["coords"])), torch.from_numpy(np.array(e["mask"]))
        cm = cb8_contacts(f, m, 3)
        got, sk = entry_rows(store, eid, by_entry[eid], cm, tuple(meta["element_types"]), meta["loop_axis"], int(meta["min_len"]),
                             dssp_def="h_bond")  # the production index: whole-chain pydssp, cut to the domain
        rows.update({r["member_id"]: r for r in got})
        cbits[eid] = np.packbits(cm.numpy().astype(bool).reshape(-1))
        skips += sk
    index_path = os.path.join(TOY, "index.pt")
    merge_rows(store, rows, cbits, skips, meta, index_path)
    return dict(store=cus.UnitStore(os.path.join(TOY, "store")), index_path=index_path, index=torch.load(index_path, weights_only=False))


def _transform(toy, **kw):
    from proteinfoundation.datasets.cat_pair_data import CATPairReferenceTransform
    return CATPairReferenceTransform(toy["index_path"], usalign=USALIGN, **{"seed": 1, **TR_KW, **kw})


def test_fast_ca_writer_identical_and_prime(tmp_path):
    from proteinfoundation.datasets.cat_pair_data import write_ca_pdb as fast
    from proteinfoundation.utils.precompute_synthetic_topology_index import write_ca_pdb as slow
    rng = np.random.default_rng(0)
    for n in (1, 7, 137, 530):
        ca = (rng.normal(size=(n, 3)) * 25).astype(np.float32)
        present = rng.random(n) > 0.15
        present[0] = True
        m0 = slow(ca, present, str(tmp_path / "a.pdb"))
        m1 = fast(ca, present, str(tmp_path / "b.pdb"))
        assert m0 == m1 and (tmp_path / "a.pdb").read_text() == (tmp_path / "b.pdb").read_text()
    os.makedirs(tmp_path / "shards" / "s0000")
    np.save(tmp_path / "shards" / "s0000" / "x.npy", np.arange(10, dtype=np.int64))
    assert cus.prime_page_cache(str(tmp_path)) > 80


def test_source_weights_and_sampler_mixture():
    from proteinfoundation.datasets.cat_pair_data import CATUnitDataset
    ds = CATUnitDataset.__new__(CATUnitDataset)
    ds.members = pd.DataFrame({"cat": ["a", "a", "a", "b", "b", "c", "d", "d"], "kind": ["cath", "ted", "ted", "ted", "ted", "cath", "cath", "cath"]})
    w = ds.member_weights_by_cat(0.3)
    assert [round(sum(x), 6) for x in w] == [1.0] * 4
    assert w[0] == pytest.approx([0.3, 0.35, 0.35]) and w[1] == pytest.approx([0.5, 0.5]) and w[2] == [1.0] and w[3] == pytest.approx([0.5, 0.5])
    by_cat = [[0, 1, 2], [3, 4], [5], [6, 7]]
    n_cath, n = 0, 4000
    for ep in range(n // 4):
        s = CATUniformSampler(by_cat, seed=5, shard=False, weights_by_cat=w)
        s.set_epoch(ep)
        got = list(s)
        n_cath += sum(g in (0, 5, 6, 7) for g in got)
    # CATs a (p 0.3), b (0), c (1), d (1): expected CATH draws per epoch 0.3 + 0 + 1 + 1
    assert n_cath / (n // 4) == pytest.approx(2.3, abs=0.1)
    from proteinfoundation.datasets.epoch_batch_plan import build_epoch_plan
    cath_plan = 0
    for ep in range(500):
        plan = build_epoch_plan(by_cat, [100] * 8, 2, [128], 3, ep, 1, cluster_weights=w)
        cath_plan += sum(i in (0, 5, 6, 7) for b in plan[0] for i in b)
    assert cath_plan / 500 == pytest.approx(2.3, abs=0.15)
    plan_uniform = build_epoch_plan(by_cat, [100] * 8, 2, [128], 3, 0, 1)
    assert plan_uniform == build_epoch_plan(by_cat, [100] * 8, 2, [128], 3, 0, 1, cluster_weights=None)


@needs_toy
def test_pairs_are_nonself_same_cat_and_aligned(toy):
    from proteinfoundation.datasets.cat_pair_data import CATUnitDataset
    ds = CATUnitDataset(os.path.join(TOY, "store"), "train", transform=_transform(toy))
    mem_tab = toy["store"].members.set_index("member_id")
    fracs = []
    for i in range(len(ds)):
        g, mem = ds[i], ds.members.iloc[i]
        assert int(g.coords.shape[0]) == ds.lengths[i] == int(g.ref_align_target.shape[0])
        assert g.topology_missing_ref.item() == 0
        t = mem_tab.loc[g.topology_ref_id]
        assert t["entry_id"] != mem["entry_id"] and t["cat"] == mem["cat"] and t["split"] == "train"
        n_he = int(g.topology_he_tokens.numel())
        assert int(g.ref_align_target.max()) < n_he and int(g.ref_align_target.min()) >= -1
        assert g.contact_map_confind.shape == (g.coords.shape[0],) * 2
        fracs.append(float((g.ref_align_target >= 0).float().mean()))
    print("aligned fraction of the query per pair: min %.2f median %.2f max %.2f over %d pairs" % (min(fracs), sorted(fracs)[len(fracs) // 2], max(fracs), len(fracs)))
    assert min(fracs) > 0.0


@needs_toy
def test_domain_cut_and_numbering(toy):
    from proteinfoundation.datasets.cat_pair_data import CATUnitDataset
    ds = CATUnitDataset(os.path.join(TOY, "store"), "train")
    two_seg = ds.members[ds.members.seg.str.contains(";")]
    assert len(two_seg) > 0, "the toy has no discontinuous domain"
    i = int(two_seg.index[0])
    g, mem = ds[i], ds.members.iloc[i]
    pos = cus.seg_positions(mem["seg"])
    entry = toy["store"].entry(mem["entry_id"])
    assert g.coords.shape[0] == len(pos) < toy["store"].entries.set_index("entry_id").loc[mem["entry_id"], "n_res"]
    assert np.array_equal(g.residue_pdb_idx.numpy(), np.array(entry["resnum"])[pos]), "residue_pdb_idx must stay un-renumbered"
    assert (np.diff(g.residue_pdb_idx.numpy()) > 1).any(), "the segment gap must stay visible"
    assert g.contact_map_confind.shape == (len(pos), len(pos))
    row = {m: k for k, m in enumerate(toy["index"]["ids"])}[mem["member_id"]]
    a, b = int(toy["index"]["ca_offset"][row]), int(toy["index"]["ca_offset"][row + 1])
    assert b - a == len(pos), "the stored template CA / element map must cover exactly the domain"


@needs_toy
def test_self_alignment_reproduces_element_map(toy):
    from proteinfoundation.datasets.cat_pair_data import CATUnitDataset
    tr = _transform(toy)
    tr._ensure_loaded()
    ds = CATUnitDataset(os.path.join(TOY, "store"), "train")
    for i in range(len(ds)):
        g, mem = ds[i], ds.members.iloc[i]
        row = tr._id_to_row[mem["member_id"]]
        a, b = int(tr._index["ca_offset"][row]), int(tr._index["ca_offset"][row + 1])
        elem = tr._index["elem_flat"][a:b].long()
        n_he = int(elem.max()) + 1
        got = tr._cat_align(g, row, n_he)
        assert torch.equal(got, elem), "USalign of a domain onto itself must give the identity element map"


@needs_toy
def test_determinism_exclusions_and_missing(toy):
    from proteinfoundation.datasets.cat_pair_data import CATUnitDataset
    from proteinfoundation.datasets.topology_reference import MASK_REF_ID
    ds_plain = CATUnitDataset(os.path.join(TOY, "store"), "train")

    def refs(**kw):
        torch.manual_seed(0)
        tr = _transform(toy, **kw)
        return [tr(ds_plain[i]).topology_ref_id for i in range(len(ds_plain))]

    assert refs() == refs(), "same seed must give the same template draws"
    src = toy["store"].entries.set_index("entry_id").src_unit
    mem_tab = toy["store"].members.set_index("member_id")
    for i, ref in enumerate(refs(exclude_own_synthetic=True)):
        assert src[mem_tab.loc[ref, "entry_id"]] != src[ds_plain.members.iloc[i]["entry_id"]]
    g = _transform(toy, drop_prob=1.0)(ds_plain[0])
    assert g.topology_ref_id == MASK_REF_ID and g.topology_missing_ref.item() == 0
    tr = _transform(toy)
    tr._ensure_loaded()
    tr._pick_cat_template = lambda row: -1
    g = tr(ds_plain[0])
    assert g.topology_ref_id == MASK_REF_ID and g.topology_missing_ref.item() == 1


@needs_toy
def test_fixed_validation_pairs(toy):
    from proteinfoundation.datasets.cat_pair_data import CATUnitDataset
    store = os.path.join(TOY, "store")

    def run(seed_torch, transform_seed, fixed):
        torch.manual_seed(seed_torch)
        ds = CATUnitDataset(store, "train", transform=_transform(toy, seed=transform_seed), fixed_pair_seed=fixed)
        out = [ds[i] for i in range(len(ds))]
        return [(g.topology_ref_id, g.ref_align_target.tolist(), g.topology_he_tokens.tolist(), hasattr(g, "pair_seed")) for g in out]

    a, b = run(0, 1, 0), run(5, 9, 0)
    assert a == b, "fixed validation: the same pair and reference for any torch / transform seed"
    assert not any(x[3] for x in a), "pair_seed must be consumed by the transform"
    assert run(0, 1, 0) != run(0, 1, 7), "a different fixed seed must change the draws"


@needs_toy
def test_preloaded_index_worker_generator(toy):
    tr = _transform(toy, index_mmap=False)
    tr._ensure_loaded()
    assert tr._generator_pid == os.getpid()
    tr._generator_pid = -1  # as a forked worker sees it: index present, generator belongs to the parent
    tr._ensure_loaded()
    assert tr._generator_pid == os.getpid()


@needs_toy
def test_preloaded_transform_pickles_without_the_index(toy):
    import pickle
    tr = _transform(toy, index_mmap=False)
    tr._ensure_loaded()
    blob = pickle.dumps(tr)
    assert len(blob) < 1_000_000, len(blob)
    tr2 = pickle.loads(blob)
    assert tr2._index is None and tr2._generator is None
    tr2._ensure_loaded()
    assert tr2._index is not None and tr2._generator_pid == os.getpid()


@needs_toy
def test_validation_sampling_hooks(toy):
    from proteinfoundation.datasets.cat_pair_data import CATUnitDataset
    ds = CATUnitDataset(os.path.join(TOY, "store"), "train", transform=_transform(toy))
    ids = [ds.members.member_id.iloc[0], ds.members.member_id.iloc[-1], ds.members.member_id.iloc[0]]
    sub = CATUnitDataset(os.path.join(TOY, "store"), "train", transform=None, member_ids=ids)
    assert list(sub.members.member_id) == ids and len(sub) == 3
    tr = _transform(toy)
    got = [tr.nonself_reference(i, 120, seed=0) for i in ids]
    again = [tr.nonself_reference(i, 120, seed=0) for i in ids]
    mem_tab = toy["store"].members.set_index("member_id")
    for i, g, a in zip(ids, got, again):
        assert g is not None and g[1] == a[1], "the same (seed, member) must give the same reference"
        assert mem_tab.loc[g[1], "entry_id"] != mem_tab.loc[i, "entry_id"] and mem_tab.loc[g[1], "cat"] == mem_tab.loc[i, "cat"]
        assert g[0]["topology_he_tokens"].numel() > 0
    assert tr.nonself_reference("does_not_exist", 120, seed=0) is None


@needs_toy
def test_datamodule_batches(toy):
    from proteinfoundation.datasets.cat_pair_data import CATPairLightningDataModule
    from proteinfoundation.datasets.transforms import ChainBreakPerResidueTransform, ContactMapTransform, DSSPTargetTransform, GlobalRotationTransform
    chain = [GlobalRotationTransform(), ChainBreakPerResidueTransform(), DSSPTargetTransform(),
             ContactMapTransform(contact_method="confind", confind_contact_threshold=0.01), _transform(toy)]
    dm = CATPairLightningDataModule(os.path.join(TOY, "store"), cath_draw_prob=0.3, transforms=chain, batch_size=2, num_workers=2, epoch_batch_plan=True,
                                    epoch_batch_plan_len_edges=[64, 128, 192, 256, 320, 384, 448, 512], cluster_sampler_seed=0)
    assert dm.data_dir.name == "store"
    dm.setup("fit")
    progress = SimpleNamespace(current=SimpleNamespace(processed=0))
    dm.trainer = SimpleNamespace(current_epoch=0, fit_loop=SimpleNamespace(epoch_loop=SimpleNamespace(batch_progress=progress)), reload_dataloaders_every_n_epochs=0)
    dl = dm.train_dataloader()
    batches = list(dl)
    assert len(batches) == len(dl.batch_sampler) and len(batches) > 0
    b = batches[0]
    for key in ("contact_map", "ref_align_target", "topology_he_tokens", "topology_he_feat", "residue_type", "coord_mask", "dssp_target"):
        assert key in b, key
    assert b["ref_align_target"].shape == b["residue_type"].shape == b["dssp_target"].shape
    assert b["contact_map"].shape[1:] == b["residue_type"].shape[1:] * 2
    served = sum(int(x["residue_type"].shape[0]) for x in batches)
    assert served >= 2, "an epoch serves one member per CAT (2 CATs in the toy)"


@needs_toy
def test_sse_tmalign_smooth_whole_entry_runs(toy):
    """v3 SSE run: tmalign_smooth tokens come from the whole entry's CA cut to the member, projected onto the stored elements."""
    store_dir = os.path.join(TOY, "store")
    tr = _transform(toy, dssp_def="tmalign_smooth", store_dir=store_dir)
    tr._ensure_loaded()
    rows = [int(tr._id_to_row[m]) for m in toy["store"].members.member_id if m in tr._id_to_row]
    assert rows, "toy index has no rows"
    n_multi = 0
    for row in rows:
        entry_id, seg = tr._member_meta[str(tr._index["ids"][row])]
        n_multi += ";" in seg
        e = toy["store"].entry(entry_id)
        ca = torch.from_numpy(np.array(e["coords"][:, 1])).float()[None]
        present = torch.from_numpy(np.array(e["mask"][:, 1])).bool()[None]
        want = compute_tmalign_dssp(ca, present, smooth=True)[0][torch.from_numpy(cus.seg_positions(seg)).long()]
        assert torch.equal(tr._entry_tmalign_ss(row), want)
        runs = tr._resolve_row_reference_inputs(row)[0]
        assert runs == dssp_to_runs(want, min_len=tr.alphabet.min_len), entry_id
    feats = tr._build_reference(rows[0], 40, augment=False)
    assert feats["topology_he_tokens"].numel() > 0
    print(f"tmalign_smooth SSE rows checked: {len(rows)} ({n_multi} multi-segment members)")
    # h_bond keeps the stored runs exactly
    th = _transform(toy, dssp_def="h_bond", store_dir=store_dir)
    th._ensure_loaded()
    assert th._resolve_row_reference_inputs(rows[0])[0] == th._runs_for(rows[0])


@needs_toy
def test_topology_row_defaults_unchanged(toy):
    """The T8 builder calls topology_row with five arguments; the new keyword defaults must reproduce its module-global behaviour."""
    from proteinfoundation.utils import precompute_synthetic_topology_index as pre
    e = toy["store"].entry(toy["store"].entries.entry_id.iloc[0])
    f, m = torch.from_numpy(np.array(e["coords"])), torch.from_numpy(np.array(e["mask"]))
    cm = pre.cb8_contacts(f, m, 3)
    dssp = torch.randint(0, 3, (f.shape[0],))
    a = pre.topology_row(cm, f, m, dssp, 1)
    b = pre.topology_row(cm, f, m, dssp, 1, element_types=pre._ELEMENT_TYPES, loop_axis=pre._LOOP_AXIS)
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2] and a[3] == b[3] and np.array_equal(a[5], b[5])


def test_cat_pair_mpnn_chunk9_end_to_end(tmp_path):
    """CPU integration test for CATPairReferenceTransform(reference_mode='mpnn_chunk9') + DensePaddingDataLoader + ContactMapTriV2."""
    import stat
    from proteinfoundation.datasets.cat_pair_data import CATPairLightningDataModule, CATPairReferenceTransform, CATUnitDataset
    from proteinfoundation.datasets.sse_topology import N_PAIR_FEATURES, PAIR_FEATURE_NAMES, STRUCTURAL_PAIR_FEATURES
    from proteinfoundation.datasets.transforms import ChainBreakPerResidueTransform, ContactMapTransform, DSSPTargetTransform
    from proteinfoundation.nn.mpnn_topology_encoder import TEMPLATE_SEQ_MASK_TOKEN
    from proteinfoundation.utils.precompute_cat_pair_index import entry_rows, merge_rows

    # 1. Build a realistic synthetic UnitStore with 2 CATs, 4 entries (including a discontinuous two-segment domain)
    store_dir = tmp_path / "store"
    rng = np.random.default_rng(7)
    entries, ents = [], []
    lengths = [22, 30, 19, 25]
    for k, n in enumerate(lengths):
        # Idealised alpha-carbon trace so TMalign smooth DSSP & ProteinMPNN distances are well-formed
        t_idx = np.arange(n, dtype=np.float32)
        ca = np.stack([1.5 * t_idx, 2.3 * np.cos(t_idx * 1.7), 2.3 * np.sin(t_idx * 1.7)], axis=-1)
        coords = np.zeros((n, 37, 3), dtype=np.float32)
        coords[:, 0] = ca + np.array([-0.5, 0.4, 0.0], dtype=np.float32)  # N
        coords[:, 1] = ca                                                  # CA
        coords[:, 2] = ca + np.array([0.6, 0.3, 0.0], dtype=np.float32)    # C
        coords[:, 4] = ca + np.array([0.8, 1.4, 0.2], dtype=np.float32)    # O
        mask = np.zeros((n, 37), dtype=bool)
        mask[:, [0, 1, 2, 4]] = True
        entries.append(dict(
            aatype=rng.integers(0, 20, n),
            resnum=np.arange(n) + 100,
            mask=mask,
            coords=coords,
        ))
        ents.append(dict(entry_id=f"u{k}", kind="cath" if k % 2 == 0 else "ted", src_unit=f"u{k}", n_res=n, shard=0, row=k))
    cus.write_shard(str(store_dir / "shards" / "s0000"), entries)
    pd.DataFrame(ents).to_csv(store_dir / "entries.tsv", sep="\t", index=False)
    pd.DataFrame(dict(
        member_id=["u0@1.10.8", "u1@1.10.8", "u2@2.40.10", "u3@2.40.10"],
        entry_id=["u0", "u1", "u2", "u3"],
        cat=["1.10.8", "1.10.8", "2.40.10", "2.40.10"],
        split=["train", "train", "train", "train"],
        role=["query", "query", "query", "query"],
        seg=["0-22", "0-12;16-30", "0-19", "0-25"],  # u1@1.10.8 is discontinuous (gap of 4 residues)
    )).to_csv(store_dir / "members.tsv", sep="\t", index=False)

    store = cus.UnitStore(str(store_dir))
    by_entry = {e: g for e, g in store.members.groupby("entry_id")}

    # Lightweight deterministic USalign stub emitting exact default USalign text format for `usalign_pairs`
    import sys as _sys
    fake_usalign = tmp_path / "fake_usalign"
    fake_usalign.write_text(
        f"#!{_sys.executable}\n"
        "import sys\n"
        "args = [a for a in sys.argv[1:] if not a.startswith('-') and a != '0']\n"
        "def n_ca(p):\n"
        "    return sum(1 for ln in open(p) if ln.startswith('ATOM') and ln[12:16].strip() == 'CA')\n"
        "nq, nr = n_ca(args[0]), n_ca(args[1])\n"
        "m = min(nq, nr)\n"
        "print(f'TM-score= 0.75000 (normalized by length of Structure_1: L={nq}, d0=5.00)')\n"
        'print(\'(":" denotes residue pairs of d < 5.0 Angstrom, "." denotes other aligned residues)\')\n'
        "print('G' * m + 'G' * (nq - m) + '-' * max(0, nr - m))\n"
        "print(':' * m + ' ' * abs(nq - nr))\n"
        "print('G' * m + '-' * max(0, nq - m) + 'G' * (nr - m))\n"
    )
    fake_usalign.chmod(fake_usalign.stat().st_mode | stat.S_IEXEC)

    # 2. Build BOTH an SSE index (element_types=[0,1,2]) AND a native mpnn_chunk9 index (element_types=[1])
    sse_meta = dict(
        pair_feature_mean=[0.0] * N_PAIR_FEATURES,
        pair_feature_std=[1.0] * N_PAIR_FEATURES,
        elem_feature_mean=8.0,
        elem_feature_std=2.0,
        element_types=[0, 1, 2],
        loop_axis="end_to_end",
        min_len=1,
        dssp_def="tmalign_smooth",
        contact_def="confind",
        pair_feature_names=list(PAIR_FEATURE_NAMES),
        structural_feature_names=list(STRUCTURAL_PAIR_FEATURES),
    )
    c9_meta = dict(sse_meta, element_types=[1], loop_axis=None, dssp_def="mpnn_chunk9")

    for idx_name, meta, ddef in (("sse_cat.pt", sse_meta, "tmalign_smooth"), ("c9_cat.pt", c9_meta, "mpnn_chunk9")):
        rows, cbits, skips = {}, {}, []
        for k, eid in enumerate(store.entries.entry_id):
            n = lengths[k]
            cm = torch.from_numpy((np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]) <= 5).astype(np.float32))
            cm.fill_diagonal_(0.0)
            got, sk = entry_rows(store, eid, by_entry[eid], cm, tuple(meta["element_types"]), meta["loop_axis"], 1, dssp_def=ddef)
            rows.update({r["member_id"]: r for r in got})
            cbits[eid] = np.packbits((cm.numpy() > 0.5).reshape(-1))
            skips += sk
        merge_rows(store, rows, cbits, skips, meta, str(tmp_path / idx_name))

    # 3. Verify CATPairReferenceTransform(reference_mode="mpnn_chunk9") works identically on BOTH indices!
    for idx_file in ("sse_cat.pt", "c9_cat.pt"):
        tr = CATPairReferenceTransform(
            str(tmp_path / idx_file),
            usalign=str(fake_usalign),
            store_dir=str(store_dir),
            reference_mode="mpnn_chunk9",
            chunk_size=9,
            template_seq_mask_prob=0.25,
            sse_types=[1, 2],
            element_types=[1],
            elem_features=True,
            token_mask_prob=0.1,
            drop_prob=0.0,
            seed=42,
        )
        ds = CATUnitDataset(str(store_dir), "train", transform=tr)
        g0 = ds[0]  # query u0@1.10.8 -> must pick template u1@1.10.8 (discontinuous seg "0-12;16-30", L_t = 26 -> 3 chunks)
        assert g0.topology_ref_id == "u1@1.10.8"
        assert int(g0.topology_he_tokens.numel()) == 3  # ceil(26 / 9) = 3 chunks
        assert g0.template_backbone_coords.shape == (26, 4, 3)
        assert g0.template_backbone_mask.shape == (26,)
        assert bool((g0.template_backbone_mask == 1.0).all()), "coordinate mask must remain unmasked"
        # Discontinuous segment gap in template_residue_idx must be preserved (jump of 5 at boundary 12)
        diffs = torch.diff(g0.template_residue_idx)
        assert int(diffs.max().item()) == 5
        # Alignment target maps query residues onto chunk indices 0..2
        assert int(g0.ref_align_target.max().item()) < 3 and int(g0.ref_align_target.min().item()) >= -1

        # Verify 25% i.i.d. sequence masking is active in forward (augment=True) and OFF in nonself_reference (augment=False)
        masked_fracs = [float((ds[0].template_aatype == TEMPLATE_SEQ_MASK_TOKEN).float().mean()) for _ in range(40)]
        assert 0.10 < np.mean(masked_fracs) < 0.40
        ns_feats, ns_id = tr.nonself_reference("u0@1.10.8", 22, seed=0)
        assert ns_id == "u1@1.10.8"
        assert not bool((ns_feats["template_aatype"] == TEMPLATE_SEQ_MASK_TOKEN).any())

        # Verify dropped/masked reference emits fixed ceil(L / 9) chunks
        tr_drop = CATPairReferenceTransform(
            str(tmp_path / idx_file),
            usalign=str(fake_usalign),
            store_dir=str(store_dir),
            reference_mode="mpnn_chunk9",
            chunk_size=9,
            sse_types=[1, 2],
            element_types=[1],
            elem_features=True,
            drop_prob=1.0,
        )
        gd = CATUnitDataset(str(store_dir), "train", transform=tr_drop)[0]
        assert int(gd.topology_he_tokens.numel()) == 3  # ceil(22 / 9) = 3
        assert gd.template_backbone_coords.shape == (27, 4, 3)
        assert bool((gd.template_aatype == TEMPLATE_SEQ_MASK_TOKEN).all())

    # 4. Verify DensePaddingDataLoader batching + ContactMapTriV2(reference_mode="mpnn_chunk9") forward & backward!
    from proteinfoundation.nn.contact_map_tri_v2 import ContactMapTriV2

    tr_batch = CATPairReferenceTransform(
        str(tmp_path / "sse_cat.pt"),
        usalign=str(fake_usalign),
        store_dir=str(store_dir),
        reference_mode="mpnn_chunk9",
        chunk_size=9,
        template_seq_mask_prob=0.25,
        sse_types=[1, 2],
        element_types=[1],
        elem_features=True,
        token_mask_prob=0.1,
        drop_prob=0.25,
        seed=9,
    )
    chain = [
        ChainBreakPerResidueTransform(),
        DSSPTargetTransform(dssp_def="tmalign_smooth", overwrite=True),
        ContactMapTransform(contact_method="confind", confind_contact_threshold=0.01),
        tr_batch,
    ]
    dm = CATPairLightningDataModule(
        str(store_dir),
        cath_draw_prob=0.5,
        transforms=chain,
        batch_size=2,
        num_workers=2,
        epoch_batch_plan=False,
        cluster_sampler_seed=0,
    )
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    for k in ("template_backbone_coords", "template_backbone_mask", "template_aatype", "template_residue_idx"):
        assert k in batch, f"missing {k} after DensePaddingDataLoader collate"

    B, Lp = batch["residue_type"].shape
    net = ContactMapTriV2(
        pair_dim=64,
        tri_hidden=64,
        n_blocks_ref=1,
        n_blocks_query=1,
        transition_hidden=128,
        dim_cond=64,
        max_topology_he_len=32,
        max_rel_pos=32,
        topology_vocab_size=45,
        n_elem_features=1,
        pair_ref_features="both",
        query_pos="index",
        reference_mode="mpnn_chunk9",
        align_head={"enabled": True},
        mlm_head={"enabled": True},
        compile={"enabled": False},
    )
    with torch.no_grad():
        torch.nn.init.normal_(net.out.weight, std=0.02)
        torch.nn.init.normal_(net.align_head.weight, std=0.02)
        torch.nn.init.normal_(net.align_none.weight, std=0.02)
    nn_in = dict(batch)
    nn_in["mask"] = batch["mask_dict"]["coords"][..., 0, 0].bool()
    nn_in["contact_map_t"] = torch.rand(B, Lp, Lp)
    nn_in["t"] = torch.rand(B)
    out = net(nn_in)
    assert "mlm_logits" not in out
    loss = out["contact_map_logits"].mean() + out["align_logits"].mean() + out["align_none_logits"].mean()
    loss.backward()
    trainable_no_grad = [n for n, p in net.mpnn_topo.named_parameters() if p.requires_grad and p.grad is None]
    assert not trainable_no_grad, f"MPNNChunk9TopologyModule trainable params missing grad: {trainable_no_grad}"



def _chunk9_toy(tmp_path):
    """The synthetic UnitStore (2 CATs, 4 entries, one discontinuous domain), its SSE index and a USalign stub."""

    store_dir = tmp_path / "store"
    rng = np.random.default_rng(7)
    entries, ents = [], []
    lengths = [22, 30, 19, 25]
    for k, n in enumerate(lengths):
        t_idx = np.arange(n, dtype=np.float32)
        ca = np.stack([1.5 * t_idx, 2.3 * np.cos(t_idx * 1.7), 2.3 * np.sin(t_idx * 1.7)], axis=-1)
        coords = np.zeros((n, 37, 3), dtype=np.float32)
        coords[:, 0] = ca + np.array([-0.5, 0.4, 0.0], dtype=np.float32)
        coords[:, 1] = ca
        coords[:, 2] = ca + np.array([0.6, 0.3, 0.0], dtype=np.float32)
        coords[:, 4] = ca + np.array([0.8, 1.4, 0.2], dtype=np.float32)
        mask = np.zeros((n, 37), dtype=bool)
        mask[:, [0, 1, 2, 4]] = True
        entries.append(dict(aatype=rng.integers(0, 20, n), resnum=np.arange(n) + 100, mask=mask, coords=coords))
        ents.append(dict(entry_id=f"u{k}", kind="cath" if k % 2 == 0 else "ted", src_unit=f"u{k}", n_res=n, shard=0, row=k))
    cus.write_shard(str(store_dir / "shards" / "s0000"), entries)
    pd.DataFrame(ents).to_csv(store_dir / "entries.tsv", sep="\t", index=False)
    pd.DataFrame(dict(
        member_id=["u0@1.10.8", "u1@1.10.8", "u2@2.40.10", "u3@2.40.10"],
        entry_id=["u0", "u1", "u2", "u3"],
        cat=["1.10.8", "1.10.8", "2.40.10", "2.40.10"],
        split=["train"] * 4,
        role=["query"] * 4,
        seg=["0-22", "0-12;16-30", "0-19", "0-25"],
    )).to_csv(store_dir / "members.tsv", sep="\t", index=False)
    store = cus.UnitStore(str(store_dir))
    by_entry = {e: g for e, g in store.members.groupby("entry_id")}

    fake_usalign = tmp_path / "fake_usalign"
    fake_usalign.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "args = [a for a in sys.argv[1:] if not a.startswith('-') and a != '0']\n"
        "def n_ca(p):\n"
        "    return sum(1 for ln in open(p) if ln.startswith('ATOM') and ln[12:16].strip() == 'CA')\n"
        "nq, nr = n_ca(args[0]), n_ca(args[1])\n"
        "m = min(nq, nr)\n"
        "print(f'TM-score= 0.75000 (normalized by length of Structure_1: L={nq}, d0=5.00)')\n"
        'print(\'(":" denotes residue pairs of d < 5.0 Angstrom, "." denotes other aligned residues)\')\n'
        "print('G' * m + 'G' * (nq - m) + '-' * max(0, nr - m))\n"
        "print(':' * m + ' ' * abs(nq - nr))\n"
        "print('G' * m + '-' * max(0, nq - m) + 'G' * (nr - m))\n"
    )
    fake_usalign.chmod(fake_usalign.stat().st_mode | stat.S_IEXEC)

    meta = dict(
        pair_feature_mean=[0.0] * N_PAIR_FEATURES, pair_feature_std=[1.0] * N_PAIR_FEATURES,
        elem_feature_mean=8.0, elem_feature_std=2.0, element_types=[0, 1, 2], loop_axis="end_to_end", min_len=1,
        dssp_def="tmalign_smooth", contact_def="confind",
        pair_feature_names=list(PAIR_FEATURE_NAMES), structural_feature_names=list(STRUCTURAL_PAIR_FEATURES),
    )
    rows, cbits, skips = {}, {}, []
    for k, eid in enumerate(store.entries.entry_id):
        n = lengths[k]
        cm = torch.from_numpy((np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]) <= 5).astype(np.float32))
        cm.fill_diagonal_(0.0)
        got, sk = entry_rows(store, eid, by_entry[eid], cm, tuple(meta["element_types"]), meta["loop_axis"], 1, dssp_def="tmalign_smooth")
        rows.update({r["member_id"]: r for r in got})
        cbits[eid] = np.packbits((cm.numpy() > 0.5).reshape(-1))
        skips += sk
    merge_rows(store, rows, cbits, skips, meta, str(tmp_path / "sse_cat.pt"))
    return store_dir, tmp_path / "sse_cat.pt", fake_usalign


def _chunk9_transform(store_dir, index, usalign, **kw):

    args = dict(
        usalign=str(usalign), store_dir=str(store_dir), reference_mode="mpnn_chunk9", chunk_size=9, dssp_def="tmalign_smooth",
        chunk_ss_target=True, use_template_seq=False, sse_types=[1, 2], element_types=[1], elem_features=True,
        token_mask_prob=1.0, drop_prob=0.0, seed=1,
    )
    args.update(kw)
    return CATPairReferenceTransform(str(index), **args)


def test_chunk_ss_target_labels_and_template_sequence_switch(tmp_path):

    store_dir, index, usalign = _chunk9_toy(tmp_path)
    tr = _chunk9_transform(store_dir, index, usalign)
    ds = CATUnitDataset(str(store_dir), "train", transform=tr)
    g = ds[0]  # u0@1.10.8 -> template u1@1.10.8, a 26-residue discontinuous domain = 3 chunks
    assert g.topology_ref_id == "u1@1.10.8"
    t_row = int(tr._id_to_row["u1@1.10.8"])
    entry_id, seg = tr._member_meta["u1@1.10.8"]
    e = tr._unit_store.entry(entry_id)
    pos = torch.from_numpy(cus.seg_positions(seg)).long()
    ca = torch.from_numpy(np.array(e["coords"][:, 1])).float()[None]
    present = torch.from_numpy(np.array(e["mask"][:, 1])).bool()[None]
    expected = compute_tmalign_dssp(ca, present, smooth=True)[0][pos] + 1  # whole entry, then cut to the domain
    assert int(expected.numel()) == 26
    runs = tr._runs_for(t_row)
    stored = torch.repeat_interleave(torch.tensor([t for t, _ in runs]), torch.tensor([n for _, n in runs])) + 1
    assert not torch.equal(stored, expected)  # the toy index's tmalign_smooth runs are domain-crop: the convention is visible here
    target = g.topology_chunk_ss_target
    assert target.shape == (3, 9) and target.dtype == torch.long
    flat = target.reshape(-1)
    assert torch.equal(flat[:26], expected)  # every chunk is masked (token_mask_prob = 1)
    tr_raw = _chunk9_transform(store_dir, index, usalign, dssp_def="tmalign")
    tr_raw._ensure_loaded()
    assert torch.equal(tr_raw._template_res_ss(t_row), compute_tmalign_dssp(ca, present, smooth=False)[0][pos] + 1)
    tr_hb = _chunk9_transform(store_dir, index, usalign, dssp_def="h_bond")
    tr_hb._ensure_loaded()
    with pytest.raises(ValueError, match="cannot be derived"):
        tr_hb._template_res_ss(t_row)
    assert int(flat[26]) == 0  # the residues past the chain end carry no loss
    assert set(flat.tolist()) <= {0, 1, 2, 3} and int((flat > 0).sum()) == 26

    # nothing masked -> no loss residue anywhere
    tr0 = _chunk9_transform(store_dir, index, usalign, token_mask_prob=0.0)
    g0 = CATUnitDataset(str(store_dir), "train", transform=tr0)[0]
    assert g0.topology_chunk_ss_target.shape == (3, 9) and int(g0.topology_chunk_ss_target.abs().sum()) == 0

    # use_template_seq=False hides the sequence on the training path and on the validation (non-augmented) path
    assert bool((g.template_aatype == TEMPLATE_SEQ_MASK_TOKEN).all())
    feats, ref_id = tr.nonself_reference("u0@1.10.8", 22, seed=0)
    assert ref_id == "u1@1.10.8" and bool((feats["template_aatype"] == TEMPLATE_SEQ_MASK_TOKEN).all())
    assert int(feats["topology_chunk_ss_target"].abs().sum()) == 0  # no masking without augmentation

    # the sequence stays visible when asked for (the other session's setting)
    tr_seq = _chunk9_transform(store_dir, index, usalign, use_template_seq=True, template_seq_mask_prob=0.0)
    f_seq, _ = tr_seq.nonself_reference("u0@1.10.8", 22, seed=0)
    assert not bool((f_seq["template_aatype"] == TEMPLATE_SEQ_MASK_TOKEN).any())
    tri = f_seq["template_residue_idx"]
    assert int(tri[0]) == 0 and bool((tri[1:] > tri[:-1]).all())  # template numbering = query_positions of its residue numbers

    # a dropped (fully masked) reference keeps the key, all zero: no loss on a reference the model never saw
    tr_drop = _chunk9_transform(store_dir, index, usalign, drop_prob=1.0)
    gd = CATUnitDataset(str(store_dir), "train", transform=tr_drop)[0]
    assert gd.topology_chunk_ss_target.shape == (3, 9) and int(gd.topology_chunk_ss_target.abs().sum()) == 0

    with pytest.raises(ValueError, match="mpnn_chunk9"):
        _chunk9_transform(store_dir, index, usalign, reference_mode="sse", sse_types=[0, 1, 2], element_types=[0, 1, 2])


def test_chunk_ss_loss_function():

    target = torch.tensor([[[2, 2, 3, 1, 0, 0, 0, 0, 0], [0] * 9, [-1] * 9]])  # [1, 3, 9]: one masked chunk, one unmasked, one collation pad
    logits = torch.zeros(1, 3, 9, 3)
    for r, c in enumerate([1, 1, 2, 0]):
        logits[0, 0, r, c] = 20.0  # the labels (2, 2, 3, 1) are classes (1, 1, 2, 0)
    loss, n_res, correct, classes = chunk_ss_loss(logits, target)
    assert int(n_res) == 4 and int(correct) == 4 and classes.tolist() == [1, 1, 2, 0] and float(loss) < 1e-6
    bad = torch.zeros(1, 3, 9, 3, requires_grad=True)
    loss, n_res, correct, _ = chunk_ss_loss(bad, target)
    assert abs(float(loss) - float(np.log(3.0))) < 1e-5
    loss.backward()
    assert bad.grad is not None and float(bad.grad[0, 1:].abs().sum()) == 0.0  # only the loss residues get a gradient

    empty = torch.zeros(1, 3, 9, 3, requires_grad=True)
    loss, n_res, correct, _ = chunk_ss_loss(empty, torch.zeros(1, 3, 9, dtype=torch.long))
    assert int(n_res) == 0 and float(loss) == 0.0
    loss.backward()  # the head stays in the graph when a step masks nothing
    assert empty.grad is not None


def test_chunk_ss_head_forward_backward_and_configs(tmp_path):

    store_dir, index, usalign = _chunk9_toy(tmp_path)
    chain = [
        ChainBreakPerResidueTransform(),
        DSSPTargetTransform(dssp_def="tmalign_smooth", overwrite=True),
        ContactMapTransform(contact_method="confind", confind_contact_threshold=0.01),
        _chunk9_transform(store_dir, index, usalign, token_mask_prob=0.5, drop_prob=0.0),
    ]
    dm = CATPairLightningDataModule(str(store_dir), cath_draw_prob=0.5, transforms=chain, batch_size=2, num_workers=2,
                                    epoch_batch_plan=False, cluster_sampler_seed=0)
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    assert "topology_chunk_ss_target" in batch and batch["topology_chunk_ss_target"].dtype == torch.long
    B, Lp = batch["residue_type"].shape
    T = batch["topology_he_tokens"].shape[1]
    assert batch["topology_chunk_ss_target"].shape == (B, T, 9)
    net = ContactMapTriV2(
        pair_dim=64, tri_hidden=64, n_blocks_ref=1, n_blocks_query=1, transition_hidden=128, dim_cond=64, max_topology_he_len=32,
        max_rel_pos=32, topology_vocab_size=45, n_elem_features=1, pair_ref_features="both", query_pos="seqres",
        reference_mode="mpnn_chunk9", align_head={"enabled": True}, mlm_head={"enabled": False},
        chunk_ss_head={"enabled": True}, compile={"enabled": False},
    )
    assert batch["residue_seqres_idx"].shape == (B, Lp)  # the padded loader carries the gap-preserving query positions
    assert net.mlm_head is None and net.chunk_ss_head is not None
    with torch.no_grad():
        torch.nn.init.normal_(net.out.weight, std=0.02)
        torch.nn.init.normal_(net.chunk_ss_head.weight, std=0.05)
    nn_in = dict(batch)
    nn_in["mask"] = batch["mask_dict"]["coords"][..., 0, 0].bool()
    nn_in["contact_map_t"] = torch.rand(B, Lp, Lp)
    nn_in["t"] = torch.rand(B)
    out = net(nn_in)
    assert out["chunk_ss_logits"].shape == (B, T, 9, 3)
    loss, n_res, correct, classes = chunk_ss_loss(out["chunk_ss_logits"], batch["topology_chunk_ss_target"])
    assert int(n_res) == int((batch["topology_chunk_ss_target"] > 0).sum()) and torch.isfinite(loss)
    (loss + out["contact_map_logits"].mean()).backward()
    assert net.chunk_ss_head.weight.grad is not None

    # the chunk-ablation configs parse and every transform argument they set exists on the transform

    root = os.path.join(os.path.dirname(__file__), "..", "configs")
    ds_cfg = OmegaConf.load(os.path.join(root, "datasets_config", "pdb", "cat_pair_confind_chunk9_ss.yaml"))
    ref = [t for t in ds_cfg.datamodule.transforms if t._target_.endswith("CATPairReferenceTransform")][0]
    accepted = set(inspect.signature(CATPairReferenceTransform.__init__).parameters) | set(
        inspect.signature(CATPairReferenceTransform.__mro__[1].__init__).parameters
    )
    assert set(ref) - {"_target_"} <= accepted, sorted(set(ref) - {"_target_"} - accepted)
    assert ref.reference_mode == "mpnn_chunk9" and ref.chunk_ss_target and ref.use_template_seq and ref.template_seq_mask_prob == 0.25
    assert ref.dssp_def == "tmalign_smooth"
    nn_cfg = OmegaConf.load(os.path.join(root, "experiment_config", "model", "nn", "contact_map_tri_v2_t8_chunk9.yaml"))
    assert nn_cfg.reference_mode == "mpnn_chunk9" and nn_cfg.chunk_ss_head.enabled and not nn_cfg.mlm_head.enabled
    assert nn_cfg.query_pos == "seqres" and ref.placeholder_span == "seqres"
    # v3 SSE run: T8b model (query_pos seqres) + tmalign_smooth dataset with the store and the seqres placeholder span
    v3 = OmegaConf.load(os.path.join(root, "experiment_config", "training_contact_tri_cat_confind_v3.yaml"))
    assert v3.dataset == "cat_pair_confind_t8_v3" and "contact_map_tri_v2_t8b" in str(v3.defaults)
    assert OmegaConf.load(os.path.join(root, "experiment_config", "model", "nn", "contact_map_tri_v2_t8b.yaml")).query_pos == "seqres"
    ds_v3 = OmegaConf.load(os.path.join(root, "datasets_config", "pdb", "cat_pair_confind_t8_v3.yaml"))
    ref_v3 = [t for t in ds_v3.datamodule.transforms if t._target_.endswith("CATPairReferenceTransform")][0]
    assert set(ref_v3) - {"_target_"} <= accepted, sorted(set(ref_v3) - {"_target_"} - accepted)
    assert ref_v3.dssp_def == "tmalign_smooth" and ref_v3.placeholder_span == "seqres" and "store_dir" in ref_v3
    assert ref_v3.get("reference_mode", "sse") == "sse"
    assert [t for t in ds_v3.datamodule.transforms if t._target_.endswith("DSSPTargetTransform")][0].dssp_def == "tmalign_smooth"
    assert nn_cfg.max_topology_he_len == ref.max_topology_he_len == 64
    exp_cfg = OmegaConf.load(os.path.join(root, "experiment_config", "training_contact_tri_cat_confind_chunk9_ss.yaml"))
    assert exp_cfg.dataset == "cat_pair_confind_chunk9_ss"
