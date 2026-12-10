"""Measure achieved TFLOP/s and MFU of the Spec2MolGen-v3 decoder step on the current GPU.

Three numbers, kept separate on purpose:

  1. matmul ceiling   - bf16 GEMM TFLOP/s actually reachable on this card (empirical peak).
  2. model step       - Spec2MolGen-v3 (35.6M) forward+backward+AdamW, scored with the repo's
                        own `compute_active_flops` so it is comparable to the numbers the
                        trainer prints at the end of an epoch.
  3. MFU              - model TFLOP/s divided by (a) the repo's `peak_tflops` table and
                        (b) the measured matmul ceiling. The table mixes dense and 2:4-sparse
                        vendor numbers (4090 = 330 is sparse, L4 = 121 is dense) and has no
                        entry for Ada consumer cards below 4070, where it falls back to 100.

Nothing here reads training data; the batch is synthetic tokens of the requested length.
Usage:
    PYTHONPATH=src python scripts/bench_mfu_vast.py [--ckpt PATH] [--batch 128] [--seq 48]
                                                    [--steps 20] [--compile] [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import time
import subprocess
from pathlib import Path

import torch

from casmi.nvidia_kernels import detect_nvidia_caps
from casmi.spec2mol_gen import (
    ELEM_BIN_DIM,
    ELEM_DIM,
    FP_R2_DIM,
    FORMULA_DIM,
    SLOT_DIM,
    Spec2MolGenV1,
)


def _flops_fn():
    """The trainer's own accounting, so the numbers are comparable to its epoch log."""
    try:
        from train_spec2mol_gen_v3_nvidia import compute_active_flops  # noqa: E402

        return compute_active_flops
    except (
        Exception
    ) as exc:  # trainer needs PYTHONPATH=scripts; fall back to its formula
        from casmi.spec2mol_gen import VOCAB_SIZE

        print(
            f"[bench] trainer import failed ({exc}); using inline copy of compute_active_flops",
            flush=True,
        )

        def compute_active_flops(
            n_tokens, seq_avg=50.0, mem_len=36, d_model=512, n_layers=8
        ):
            fwd_per_layer = n_tokens * (
                16.0 * d_model * d_model * 2.0
                + 2.0 * seq_avg * d_model * 2.0
                + 2.0 * mem_len * d_model * 2.0
            )
            fwd_lm = n_tokens * d_model * VOCAB_SIZE * 2.0
            return 3.0 * (n_layers * fwd_per_layer + fwd_lm)

        return compute_active_flops


def _clock_ghz() -> float | None:
    """torch 2.5 does not expose SM clock on _CudaDeviceProperties; ask nvidia-smi."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=clocks.max.sm",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        return float(out.strip().splitlines()[0]) / 1e3
    except Exception:
        return None


def _gemm_peak(dtype=torch.bfloat16, n: int = 8192, iters: int = 20) -> dict:
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tflops = 2.0 * n**3 * iters / dt / 1e12
    del a, b
    torch.cuda.empty_cache()
    return {"n": n, "iters": iters, "sec": dt, "tflops": tflops}


def _synthetic_batch(b: int, seq: int, device: str, vocab: int) -> tuple:
    """tok_seq [B, seq] with BOS at 0 and EOS last; all rows full (no padding)."""
    tok = torch.randint(4, vocab, (b, seq), device=device)
    tok[:, 0] = 1
    tok[:, -1] = 2
    q_slots = torch.randn(b, 16, SLOT_DIM, device=device)
    fp = torch.rand(b, FP_R2_DIM, device=device)
    zs = torch.randn(b, 512, device=device)
    el = torch.rand(b, ELEM_DIM + ELEM_BIN_DIM, device=device)
    fv = torch.rand(b, FORMULA_DIM, device=device)
    ms = torch.rand(b, 1, device=device)
    return tok, q_slots, fp, zs, el, fv, ms


def _bench_model(args, caps: dict, peak_flops_fn) -> dict:
    device = "cuda"
    ck = torch.load(args.ckpt, map_location=device, weights_only=True)
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    d_model = sd["tok_emb.weight"].shape[1]
    n_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
    vocab = sd["tok_emb.weight"].shape[0]
    max_len = sd["pos_emb.weight"].shape[0]
    model = Spec2MolGenV1(
        d_model=d_model, nhead=8, n_layers=n_layers, dim_ff=4 * d_model
    ).to(device)
    if "lm_head.weight" not in sd and "tok_emb.weight" in sd:
        sd["lm_head.weight"] = sd["tok_emb.weight"]
    model.load_state_dict(sd, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    model.train()

    seq = min(args.seq, max_len)
    out = {
        "ckpt": str(args.ckpt),
        "params_m": n_params / 1e6,
        "d_model": d_model,
        "n_layers": n_layers,
        "vocab": vocab,
        "max_len": max_len,
        "seq": seq,
    }
    bs = args.batch
    while True:
        try:
            batch = _synthetic_batch(bs, seq, device, vocab)
            loss = model.compute_loss(*batch)
            loss.backward()
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 16:
                raise
            bs //= 2
            out["batch_reduced_to"] = bs
            print(f"[bench] OOM -> batch {bs}", flush=True)
    opt = torch.optim.AdamW(
        model.parameters(), lr=2.5e-4, weight_decay=0.02, fused=True
    )
    loss_fn = model.compute_loss
    if args.compile:
        loss_fn = torch.compile(model.compute_loss)

    def step() -> None:
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(*batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        opt.step()

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    vram = torch.cuda.max_memory_allocated() / (1024.0**3)

    sps = args.steps / dt
    n_act = bs * (seq - 1) * args.steps  # targets, no padding
    flops = peak_flops_fn(
        n_act, seq_avg=float(seq - 1), d_model=d_model, n_layers=n_layers
    )
    tf = flops / dt / 1e12
    out.update(
        {
            "batch": bs,
            "steps": args.steps,
            "sec": dt,
            "step_per_s": sps,
            "mol_per_s": sps * bs,
            "tok_per_s": n_act / dt,
            "tflops": tf,
            "vram_gb": vram,
            "mfu_pct_vs_table": 100.0 * tf / caps["peak_tflops"],
            "mfu_pct_vs_matmul": None,
            "compiled": bool(args.compile),
        }
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="artifacts/spec2mol_gen_v3/spec2mol_gen_v3.pt")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seq", type=int, default=48)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    compute_active_flops = _flops_fn()

    caps = detect_nvidia_caps(torch.device("cuda"))
    props = torch.cuda.get_device_properties(0)
    clk_ghz = _clock_ghz()
    derived_peak = (
        props.multi_processor_count * 512 * clk_ghz / 1e3 if clk_ghz else None
    )  # Ada: bf16 dense ~= 2x FP32
    report = {
        "gpu": props.name,
        "sm": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "clock_ghz": clk_ghz,
        "vram_gb": props.total_memory / (1024**3),
        "torch": torch.__version__,
        "flash_attn": caps["flash_attn_2"],
        "peak_table_tflops": caps["peak_tflops"],
        "peak_derived_dense_tflops": derived_peak,
    }
    gemm = _gemm_peak()
    report["gemm"] = gemm
    model = _bench_model(args, caps, compute_active_flops)
    model["mfu_pct_vs_matmul"] = 100.0 * model["tflops"] / gemm["tflops"]
    report["model"] = model

    print(json.dumps(report, indent=2))
    print(
        f"[bench] {report['gpu']} | gemm {gemm['tflops']:.1f} TF | model {model['tflops']:.2f} TF "
        f"({model['mol_per_s']:.0f} mol/s, {model['tok_per_s'] / 1e3:.1f}K tok/s) | "
        f"MFU {model['mfu_pct_vs_matmul']:.1f}% vs gemm / {model['mfu_pct_vs_table']:.1f}% vs table"
        f"({caps['peak_tflops']:.0f} TF) | VRAM {model['vram_gb']:.2f} GB",
        flush=True,
    )
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
