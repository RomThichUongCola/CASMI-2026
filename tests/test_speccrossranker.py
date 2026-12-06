"""Unit tests for SpecCrossRanker-v1: shapes, warm-start, group vs window parity, gradient flow."""

from __future__ import annotations

from pathlib import Path

import torch

from casmi.specgraphnet_v3 import MAX_PEAKS, META_DIM, MOL_FEAT_DIM, PEAK_RAW_DIM
from casmi.specmolgnn import MAX_ATOMS, PAIR_TRIU_LEN, expand_graph_v1_torch
from casmi.speccrossranker import N_CAND_SLOTS, N_FRAG_SLOTS, SLOT_DIM, SpecCrossRankerV1


def test_speccrossranker_parity_and_backward() -> None:
    torch.manual_seed(42)
    b, s, p = 16, 4, 32
    model = SpecCrossRankerV1(peak_layers=2, fusion_layers=1, mol_blocks=1, gnn_layers=2, dropout=0.0)
    model.eval()

    peaks = torch.randn(b, s, p, PEAK_RAW_DIM)
    meta = torch.randn(b, s, META_DIM)
    add_id = torch.randint(0, 6, (b, s))
    plen = torch.randint(5, p, (b, s))
    sval = torch.ones((b, s), dtype=torch.bool)
    mol_feat = torch.randn(b, MOL_FEAT_DIM)
    atom_u8 = torch.randint(0, 5, (b, MAX_ATOMS, 6), dtype=torch.uint8)
    n_atoms = torch.randint(6, 40, (b,), dtype=torch.uint8)
    pair_triu = torch.randint(0, 16, (b, PAIR_TRIU_LEN), dtype=torch.uint8)
    atom_feat, _, _ = expand_graph_v1_torch(atom_u8, n_atoms, pair_triu)

    with torch.no_grad():
        sout = model.encode_spectra(peaks, meta, add_id, plen, sval)
        mout = model.encode_molecules(mol_feat, atom_feat, n_atoms, pair_triu)
        assert sout["q_slots"].shape == (b, N_FRAG_SLOTS, SLOT_DIM)
        assert mout["c_slots"].shape == (b, N_CAND_SLOTS, SLOT_DIM)
        # Check exact parity between score_groups (training) and score_query_candidates (inference)
        g_scores = model.pair_head.score_groups(sout["q_slots"], mout["c_slots"], sout["z_spec"], mout["z_mol"], group_size=8)
        assert g_scores.shape == (2, 8, 8)
        for gi in range(2):
            off = gi * 8
            for qi in range(8):
                w_sc = model.pair_head.score_query_candidates(
                    sout["q_slots"][off + qi],
                    mout["c_slots"][off : off + 8],
                    sout["z_spec"][off + qi],
                    mout["z_mol"][off : off + 8],
                )
                diff = (g_scores[gi, qi] - w_sc).abs().max().item()
                assert diff < 1e-5, f"group vs window parity diff={diff}"

    # Check gradient flow through ALL branches (spectrum, FP, 2D Graphormer, cross-attention head)
    model.train()
    sout = model.encode_spectra(peaks, meta, add_id, plen, sval)
    mout = model.encode_molecules(mol_feat, atom_feat, n_atoms, pair_triu)
    mids = torch.arange(b, dtype=torch.long)
    losses = model.compute_losses(
        sout, mout, mids,
        torch.randint(0, 2, (b, 4096)).float(),
        torch.randn(b, 11),
        torch.randint(0, 2, (b, 6)).float(),
        group_size=8,
    )
    losses["total"].backward()
    assert model.peak_slot_pool.queries.grad is not None
    assert model.graph_slot_pool.queries.grad is not None
    assert model.mol_encoder.spd_emb.weight.grad is not None
    assert model.mol_in[0].weight.grad is not None
    assert model.pair_head.mlp[-1].weight.grad is not None


def test_speccrossranker_warmstart_real_ckpts() -> None:
    v35 = Path("artifacts/specgraphnet_v35/specgraphnet_v35_fold0.pt")
    gnn = Path("artifacts/specmolgnn_v1/specmolgnn_v1_fold0.pt")
    if not (v35.exists() and gnn.exists()):
        return
    model = SpecCrossRankerV1()
    stats = model.load_pretrained_backbones(v35, gnn)
    assert stats["loaded_v35"] > 100, stats
    assert stats["loaded_gnn"] > 50, stats
    groups = model.get_param_groups()
    assert len(groups) == 4
    total_p = sum(len(g["params"]) for g in groups)
    assert total_p == sum(1 for p in model.parameters() if p.requires_grad)
