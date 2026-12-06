"""Evaluate a spectrum-to-SMILES generator on the held-out Class-3 proxy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from .prepare_gen_train import normalize_adduct
    from .train_gen_bf16 import (
        N_BINS,
        adduct_id,
        bin_spectrum,
        instrument_id,
        make_model,
        metadata_vector,
    )
except ImportError:
    from prepare_gen_train import normalize_adduct
    from train_gen_bf16 import (
        N_BINS,
        adduct_id,
        bin_spectrum,
        instrument_id,
        make_model,
        metadata_vector,
    )


def _key14(smiles: str) -> str | None:
    from rdkit import Chem
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    key = Chem.MolToInchiKey(mol)
    return key[:14] if key else None


def _exact_mass(smiles: str) -> float | None:
    from rdkit import Chem
    from rdkit import RDLogger
    from rdkit.Chem import Descriptors

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return float(Descriptors.ExactMolWt(mol))


def _decode(ids: list[int], itos: dict[int, str]) -> str:
    out = []
    for token in ids[1:]:
        value = itos.get(token, "")
        if value == "<eos>":
            break
        if value.startswith("<"):
            continue
        out.append(value)
    return "".join(out)


def _condition(
    model,
    spectrum: torch.Tensor,
    precursor: torch.Tensor,
    metadata: torch.Tensor,
    adduct: torch.Tensor,
    instrument: torch.Tensor,
    embedding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return model.encode_condition(
        spectrum,
        precursor,
        metadata=metadata,
        adduct_ids=adduct,
        instrument_ids=instrument,
        embeddings=embedding[None] if embedding is not None else None,
    )


@torch.inference_mode()
def beam_search(
    model,
    spectrum: np.ndarray,
    precursor: float,
    metadata: np.ndarray,
    adduct: str,
    instrument: str,
    stoi: dict[str, int],
    itos: dict[int, str],
    width: int,
    maxlen: int,
    device: torch.device,
    embedding: np.ndarray | None = None,
) -> list[str]:
    model.eval()
    spec = torch.as_tensor(spectrum[None], dtype=torch.float32, device=device)
    prec = torch.as_tensor([precursor], dtype=torch.float32, device=device)
    meta = torch.as_tensor(metadata[None], dtype=torch.float32, device=device)
    add = torch.as_tensor([adduct_id(adduct)], dtype=torch.long, device=device)
    inst = torch.as_tensor([instrument_id(instrument)], dtype=torch.long, device=device)
    emb = (
        torch.as_tensor(embedding, dtype=torch.float32, device=device)
        if embedding is not None
        else None
    )
    encoded, condition = _condition(
        model, spec, prec, meta, add, inst, embedding=emb
    )
    decoder_bias = (
        model.decoder_cond(condition).unsqueeze(1)
        if model.decoder_cond is not None
        else None
    )

    bos, eos = stoi["<bos>"], stoi["<eos>"]
    beams = [(0.0, [bos])]
    candidates: list[tuple[float, str]] = []
    for _ in range(maxlen):
        expanded: list[tuple[float, list[int]]] = []
        for score, sequence in beams:
            if sequence[-1] == eos:
                candidates.append((score, _decode(sequence, itos)))
                continue
            target = torch.as_tensor([sequence], dtype=torch.long, device=device)
            length = target.shape[1]
            hidden = (
                model.tok(target) + model.pos(torch.arange(length, device=device))[None]
            )
            if decoder_bias is not None:
                hidden = hidden + decoder_bias
            mask = torch.triu(
                torch.ones(length, length, device=device, dtype=torch.bool), 1
            )
            logits = model.decode_logits(
                hidden,
                encoded.expand(1, length, model.d_model),
                condition,
                mask,
            )[0, -1]
            log_probs = torch.log_softmax(logits, -1)
            values, indices = torch.topk(log_probs, min(width, log_probs.numel()))
            for value, index in zip(values.tolist(), indices.tolist()):
                if index in (stoi["<pad>"], bos):
                    continue
                expanded.append((score + value, sequence + [int(index)]))
        if not expanded:
            break
        beams = sorted(expanded, key=lambda item: item[0], reverse=True)[:width]
        if all(sequence[-1] == eos for _, sequence in beams):
            break

    candidates.extend((score, _decode(sequence, itos)) for score, sequence in beams)
    out: list[str] = []
    seen: set[str] = set()
    for _, smiles in sorted(candidates, key=lambda item: item[0], reverse=True):
        if not smiles or smiles in seen:
            continue
        seen.add(smiles)
        out.append(smiles)
    return out


def evaluate(
    checkpoint: Path,
    proxy_path: Path,
    beam_width: int,
    maxlen: int,
    limit: int = 0,
    embeddings_path: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obj = torch.load(checkpoint, map_location=device, weights_only=False)
    config = obj["config"]
    stoi = config["vocab"]
    itos = {index: token for token, index in stoi.items()}
    model = make_model(
        vocab_size=len(stoi),
        n_bins=N_BINS,
        d_model=config["d_model"],
        layers=config["layers"],
        maxlen=config["maxlen"],
        n_adducts=len(config["adducts"]),
        n_instruments=len(config["instruments"]),
        embedding_dim=config.get("embedding_dim", 0),
        decoder_conditioning=config.get("decoder_conditioning", False),
        decoder_film=config.get("decoder_film", False),
        use_binned_spectrum=config.get("use_binned_spectrum", True),
    ).to(device)
    model.load_state_dict(obj["model"])

    frame = pd.read_parquet(proxy_path)
    embedding_matrix = None
    if embeddings_path is not None:
        embedding_matrix = np.load(embeddings_path)
        if len(embedding_matrix) != len(frame):
            raise ValueError(
                f"embedding rows {len(embedding_matrix)} != proxy rows {len(frame)}"
            )
    if limit:
        frame = frame.iloc[:limit]
        if embedding_matrix is not None:
            embedding_matrix = embedding_matrix[:limit]
    rows = []
    for index, row in enumerate(frame.itertuples(index=False)):
        mz = np.asarray(row.ms2_mzs, dtype=np.float64)
        intensity = np.asarray(row.ms2_it, dtype=np.float64)
        if len(intensity):
            intensity = intensity / max(float(intensity.max()), 1e-9)
        precursor = float(row.precursor_mz)
        spectrum, precursor_condition = bin_spectrum(mz, intensity, precursor)
        neutral = float(getattr(row, "neutral_mass", 0.0))
        meta = metadata_vector(
            precursor,
            neutral,
            0.0,
            normalize_adduct(getattr(row, "adduct", "")),
        )
        generated = beam_search(
            model,
            spectrum,
            precursor_condition,
            meta,
            str(getattr(row, "adduct", "")),
            str(getattr(row, "instrument", "QTOF")),
            stoi,
            itos,
            width=beam_width,
            maxlen=maxlen,
            device=device,
            embedding=(
                embedding_matrix[index] if embedding_matrix is not None else None
            ),
        )
        truth = str(row.key14)
        keys = []
        smiles = []
        mass_errors = []
        for candidate in generated:
            key = _key14(candidate)
            if key and key not in keys:
                keys.append(key)
                smiles.append(candidate)
                mass = _exact_mass(candidate)
                if mass is not None and neutral > 0:
                    mass_errors.append(abs(mass - neutral))
                if len(keys) >= 25:
                    break
        rank = keys.index(truth) + 1 if truth in keys else None
        min_mass_error = min(mass_errors) if mass_errors else None
        rows.append(
            {
                "molecule_id": str(getattr(row, "accession", index)),
                "rank": rank,
                "n_valid": len(keys),
                "min_mass_error_da": min_mass_error,
                "n_mass_within_0_1da": sum(
                    error <= 0.1 for error in mass_errors
                ),
                "n_mass_within_1da": sum(error <= 1.0 for error in mass_errors),
                "smiles": smiles,
            }
        )
        if (index + 1) % 5 == 0:
            hits = [r["rank"] for r in rows if r["rank"]]
            print(
                f"[eval] {index + 1}/{len(frame)} hits={len(hits)} "
                f"valid={sum(r['n_valid'] > 0 for r in rows)}",
                flush=True,
            )

    ranks = [r["rank"] for r in rows if r["rank"]]
    mass_errors = [
        r["min_mass_error_da"]
        for r in rows
        if r["min_mass_error_da"] is not None
    ]
    return {
        "n": len(rows),
        "generated_ok": sum(r["n_valid"] > 0 for r in rows),
        "mass_within_0_1da": sum(
            r["n_mass_within_0_1da"] > 0 for r in rows
        ),
        "mass_within_1da": sum(r["n_mass_within_1da"] > 0 for r in rows),
        "median_min_mass_error_da": (
            float(np.median(mass_errors)) if mass_errors else None
        ),
        "recall25": len(ranks) / max(len(rows), 1),
        "top1": sum(rank == 1 for rank in ranks) / max(len(rows), 1),
        "mrr": sum(1.0 / rank for rank in ranks) / max(len(rows), 1),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--proxy",
        type=Path,
        default=Path("artifacts/class3_proxy.parquet"),
    )
    parser.add_argument("--beam-width", type=int, default=32)
    parser.add_argument("--maxlen", type=int, default=320)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = evaluate(
        args.checkpoint,
        args.proxy,
        beam_width=args.beam_width,
        maxlen=args.maxlen,
        limit=args.limit,
        embeddings_path=args.embeddings,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=1))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
