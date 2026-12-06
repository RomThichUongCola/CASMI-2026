"""Unit tests for Phase G Spec2MolGenV1 architecture, tokenizer, sampling, and conditioning gate."""

from __future__ import annotations

import torch

from casmi.spec2mol_gen import (
    FORMULA_DIM,
    MAX_SMILES_LEN,
    PAD_ID,
    VOCAB_SIZE,
    Spec2MolGenV1,
    detokenize_smiles,
    encode_formula_vec,
    evaluate_conditioning_gate,
    tokenize_smiles,
)


def test_tokenizer_roundtrip() -> None:
    for smi in (
        "COc1ccc(C(=O)O)cc1",
        "CC1(C)C2CCC1(C)C(=O)C2",
        "O=C(O)C1(O)CC(O)C(O)C(O)C1",
        "Cc1cc(Cl)ccc1N1CCN(CC(=O)O)CC1",
    ):
        ids = tokenize_smiles(smi)
        rec = detokenize_smiles(ids)
        assert rec == smi, f"Roundtrip mismatch: {smi} -> {rec}"


def test_forward_loss_and_sampling() -> None:
    torch.manual_seed(0)
    model = Spec2MolGenV1(d_model=128, nhead=4, n_layers=2, dim_ff=256, max_len=64)
    b, l = 4, 24
    tok_seq = torch.randint(4, VOCAB_SIZE, (b, l))
    tok_seq[:, 0] = 1
    tok_seq[:, -2:] = PAD_ID
    q_slots = torch.randn(b, 16, 128)
    fp_r2 = torch.rand(b, 4096)
    z_spec = torch.randn(b, 512)
    elem = torch.rand(b, 17)
    form = torch.from_numpy(encode_formula_vec("C15H10O6", 286.0477)).unsqueeze(0).repeat(b, 1)
    assert form.shape == (b, FORMULA_DIM)
    mass = torch.full((b, 1), 0.286)

    loss = model.compute_loss(tok_seq, q_slots, fp_r2, z_spec, elem, form, mass)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()

    # Fast parallel sampling
    samples = model.sample_smiles_batch(q_slots, fp_r2, z_spec, elem, form, mass, n_samples=4, max_new_tokens=16)
    assert len(samples) == b and all(len(r) == 4 for r in samples)

    # Conditioning gate API smoke test
    gate = evaluate_conditioning_gate(model, tok_seq, q_slots, fp_r2, z_spec, elem, form, mass, n_sample_queries=2, n_samples=2)
    for k in ("ce_cond", "ce_shuf", "ce_uncond", "delta_loss_shuffle", "first_token_L1", "valid_smiles_rate", "gate_passed"):
        assert k in gate
    print(f"SPEC2MOL_GEN_TESTS_PASSED | params={sum(p.numel() for p in model.parameters()):,} | gate_keys=OK")


if __name__ == "__main__":
    test_tokenizer_roundtrip()
    test_forward_loss_and_sampling()
