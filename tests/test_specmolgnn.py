"""Tests for SpecMolGNN-v1 2D Graphormer encoder and spectrum-graph dual encoder."""

from __future__ import annotations

import numpy as np
import torch

from casmi.specgraphnet_v3 import MAX_PEAKS, MAX_SPECTRA, META_DIM, PEAK_RAW_DIM
from casmi.specmolgnn import (
    ATOM_FEAT_EXP_DIM,
    MAX_ATOMS,
    PAIR_TRIU_LEN,
    SpecMolGNNV1,
    expand_graph_v1_torch,
    featurize_graph_v1,
)


def test_graph_featurizer_isomers_stereo_and_large_mol() -> None:
    g_ortho = featurize_graph_v1("Cc1ccccc1O")
    g_meta = featurize_graph_v1("Cc1cccc(O)c1")
    g_para = featurize_graph_v1("Cc1ccc(O)cc1")
    assert g_ortho is not None and g_meta is not None and g_para is not None
    assert g_ortho["atom_u8"].shape == (MAX_ATOMS, 6)
    assert g_ortho["pair_triu_u8"].shape == (PAIR_TRIU_LEN,)
    assert g_ortho["n_atoms"] == g_meta["n_atoms"] == g_para["n_atoms"] == 8
    # Structural isomers must have distinct shortest-path / bond matrices
    assert not np.array_equal(g_ortho["pair_triu_u8"], g_meta["pair_triu_u8"])
    assert not np.array_equal(g_meta["pair_triu_u8"], g_para["pair_triu_u8"])

    # Stereo-invariance
    g_r = featurize_graph_v1("C[C@H](O)C(=O)O")
    g_s = featurize_graph_v1("C[C@@H](O)C(=O)O")
    assert g_r is not None and g_s is not None
    assert np.array_equal(g_r["atom_u8"], g_s["atom_u8"])
    assert np.array_equal(g_r["pair_triu_u8"], g_s["pair_triu_u8"])

    # Large molecule > 63 heavy atoms must truncate safely
    g_big = featurize_graph_v1("C" * 70)
    assert g_big is not None and g_big["n_atoms"] == MAX_ATOMS


def test_expand_graph_symmetry() -> None:
    g1 = featurize_graph_v1("COc1cc(O)c2c(=O)cc(-c3ccccc3)oc2c1")
    g2 = featurize_graph_v1("CC(=O)Oc1ccccc1C(=O)O")
    assert g1 is not None and g2 is not None
    atom_u8 = torch.from_numpy(np.stack([g1["atom_u8"], g2["atom_u8"]]))
    n_atoms = torch.tensor([g1["n_atoms"], g2["n_atoms"]], dtype=torch.long)
    pair_u8 = torch.from_numpy(np.stack([g1["pair_triu_u8"], g2["pair_triu_u8"]]))
    af, bmat, smat = expand_graph_v1_torch(atom_u8, n_atoms, pair_u8)
    assert af.shape == (2, MAX_ATOMS, ATOM_FEAT_EXP_DIM)
    assert torch.equal(bmat, bmat.transpose(-1, -2))
    assert torch.equal(smat, smat.transpose(-1, -2))


def test_specmolgnn_forward_backward_and_bucketed_parity() -> None:
    torch.manual_seed(0)
    net = SpecMolGNNV1()
    net.eval()
    b = 3
    g1 = featurize_graph_v1("Cc1ccccc1O")
    g2 = featurize_graph_v1("Cc1cccc(O)c1")
    g3 = featurize_graph_v1("COc1ccccc1")
    assert g1 and g2 and g3
    af, bmat, smat = expand_graph_v1_torch(
        torch.from_numpy(np.stack([g1["atom_u8"], g2["atom_u8"], g3["atom_u8"]])),
        torch.tensor([g1["n_atoms"], g2["n_atoms"], g3["n_atoms"]], dtype=torch.long),
        torch.from_numpy(np.stack([g1["pair_triu_u8"], g2["pair_triu_u8"], g3["pair_triu_u8"]])),
    )

    peaks = torch.zeros(b, MAX_SPECTRA, MAX_PEAKS, PEAK_RAW_DIM)
    meta = torch.randn(b, MAX_SPECTRA, META_DIM)
    add_id = torch.ones(b, MAX_SPECTRA, dtype=torch.long)
    plen = torch.tensor([[10, 40, 0, 0, 0, 0], [80, 0, 0, 0, 0, 0], [20, 50, 90, 0, 0, 0]], dtype=torch.long)
    svalid = plen > 0
    for bi in range(b):
        for sj in range(MAX_SPECTRA):
            l = int(plen[bi, sj])
            if l > 0:
                peaks[bi, sj, :l] = torch.randn(l, PEAK_RAW_DIM)

    out_dense = net(peaks, meta, add_id, plen, svalid, af, torch.tensor([g1["n_atoms"], g2["n_atoms"], g3["n_atoms"]]), bmat, smat)

    # Bucketed parity check (eval mode -> dropout off)
    b0_pk, b0_mt, b0_ad, b0_pl = peaks[0, 0:1, :31], meta[0, 0:1], add_id[0, 0:1], plen[0, 0:1]
    b0_pk = torch.cat([b0_pk, peaks[2, 0:1, :31]], dim=0)
    b0_mt = torch.cat([b0_mt, meta[2, 0:1]], dim=0)
    b0_ad = torch.cat([b0_ad, add_id[2, 0:1]], dim=0)
    b0_pl = torch.cat([b0_pl, plen[2, 0:1]], dim=0)

    b1_pk = torch.cat([peaks[0, 1:2, :63], peaks[2, 1:2, :63]], dim=0)
    b1_mt = torch.cat([meta[0, 1:2], meta[2, 1:2]], dim=0)
    b1_ad = torch.cat([add_id[0, 1:2], add_id[2, 1:2]], dim=0)
    b1_pl = torch.cat([plen[0, 1:2], plen[2, 1:2]], dim=0)

    b2_pk = torch.cat([peaks[1, 0:1, :MAX_PEAKS], peaks[2, 2:3, :MAX_PEAKS]], dim=0)
    b2_mt = torch.cat([meta[1, 0:1], meta[2, 2:3]], dim=0)
    b2_ad = torch.cat([add_id[1, 0:1], add_id[2, 2:3]], dim=0)
    b2_pl = torch.cat([plen[1, 0:1], plen[2, 2:3]], dim=0)

    slot_idx = torch.full((b, MAX_SPECTRA), 6, dtype=torch.long)
    slot_idx[0, 0], slot_idx[0, 1] = 0, 2
    slot_idx[1, 0] = 4
    slot_idx[2, 0], slot_idx[2, 1], slot_idx[2, 2] = 1, 3, 5

    out_bkt = net.forward_bucketed(
        [(b0_pk, b0_mt, b0_ad, b0_pl), (b1_pk, b1_mt, b1_ad, b1_pl), (b2_pk, b2_mt, b2_ad, b2_pl)],
        slot_idx,
        svalid,
        af,
        torch.tensor([g1["n_atoms"], g2["n_atoms"], g3["n_atoms"]]),
        bmat,
        smat,
    )
    for k in ("z_spec", "z_mol", "fp_r2_logits"):
        diff = float((out_dense[k] - out_bkt[k]).abs().max())
        assert diff < 1e-5, f"{k} diff={diff}"

    net.train()
    out_tr = net(peaks, meta, add_id, plen, svalid, af, torch.tensor([g1["n_atoms"], g2["n_atoms"], g3["n_atoms"]]), bmat, smat)
    losses = net.compute_losses(out_tr, torch.randint(0, 2, (b, 4096)).float(), torch.randn(b, 11), torch.randint(0, 2, (b, 6)).float())
    losses["total"].backward()
    grads_ok = any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in net.mol_encoder.parameters())
    assert grads_ok
