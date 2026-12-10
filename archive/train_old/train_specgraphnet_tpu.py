"""Train & validate SpecGraphNet-v1 on TPU (torch_xla), CUDA, or CPU from precomputed compact cache."""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch

from casmi.specgraphnet import (
    MAX_PEAKS,
    MAX_SPECTRA,
    META_DIM,
    SpecGraphNet,
    expand_mol_feat_torch,
    expand_peaks_torch,
)


def load_val_benchmark(cache: Path) -> dict[str, Any]:
    """Load precomputed Fold-0 Class-2 NP validation benchmark from cache dir."""
    vq = np.load(cache / "val_q.npz", allow_pickle=False)
    vc = np.load(cache / "val_cand_meta.npz", allow_pickle=False)
    c_fp_u8 = np.load(cache / "val_cand_fp_u8.npy")
    c_md_fp16 = np.load(cache / "val_cand_maccs_desc_fp16.npy")

    n_q = int(vq["n_q"])
    win_flat = vq["win_flat"]
    win_offsets = vq["win_offsets"]
    q_windows = [win_flat[win_offsets[i] : win_offsets[i + 1]] for i in range(n_q)]

    return {
        "n_q": n_q,
        "q_masses": vq["q_masses"],
        "q_peaks_mz_it": vq["q_peaks_mz_it"].astype(np.float32),
        "q_meta": vq["q_meta"].astype(np.float32),
        "q_add": vq["q_add"].astype(np.int64),
        "q_plen": vq["q_plen"].astype(np.int64),
        "q_svalid": vq["q_svalid"].astype(bool),
        "q_fp_bin": (vq["q_fp_u8"] > 0).astype(np.float32),
        "q_windows": q_windows,
        "q_true_local": vq["q_true_local"].tolist(),
        "c_fp_u8": c_fp_u8,
        "c_md_fp16": c_md_fp16,
        "c_fp_bin": (c_fp_u8 > 0).astype(np.float32),
        "c_elem_t": vc["c_elem_t"].astype(np.float32),
        "c_elem_b": vc["c_elem_b"].astype(np.float32),
        "c_masses": vc["c_masses"].astype(np.float64),
    }


@torch.no_grad()
def evaluate_benchmark(
    model: SpecGraphNet,
    val_data: dict[str, Any],
    device: torch.device,
    batch_size: int = 512,
) -> dict[str, float]:
    model.eval()
    n_q = val_data["n_q"]

    pad_q = ((n_q + batch_size - 1) // batch_size) * batch_size
    q_mz_it = np.zeros((pad_q, MAX_SPECTRA, MAX_PEAKS, 2), dtype=np.float32)
    q_meta = np.zeros((pad_q, MAX_SPECTRA, META_DIM), dtype=np.float32)
    q_add = np.zeros((pad_q, MAX_SPECTRA), dtype=np.int64)
    q_plen = np.zeros((pad_q, MAX_SPECTRA), dtype=np.int64)
    q_svalid = np.zeros((pad_q, MAX_SPECTRA), dtype=bool)
    q_mz_it[:n_q] = val_data["q_peaks_mz_it"]
    q_meta[:n_q] = val_data["q_meta"]
    q_add[:n_q] = val_data["q_add"]
    q_plen[:n_q] = val_data["q_plen"]
    q_svalid[:n_q] = val_data["q_svalid"]

    z_spec_list, fp_prob_list, elem_p_list, elem_b_list = [], [], [], []
    for st in range(0, pad_q, batch_size):
        ed = st + batch_size
        t_mz_it = torch.from_numpy(q_mz_it[st:ed]).to(device)
        t_meta = torch.from_numpy(q_meta[st:ed]).to(device)
        t_add = torch.from_numpy(q_add[st:ed]).to(device)
        t_plen = torch.from_numpy(q_plen[st:ed]).to(device)
        t_svalid = torch.from_numpy(q_svalid[st:ed]).to(device)
        t_peaks = expand_peaks_torch(t_mz_it, t_meta, t_plen)
        out = model.encode_spectra(t_peaks, t_meta, t_add, t_plen, t_svalid)
        z_spec_list.append(out["z_spec"].cpu().numpy())
        fp_prob_list.append(torch.sigmoid(out["fp_logits"].float()).cpu().numpy())
        elem_p_list.append(out["elem_pred"].float().cpu().numpy())
        elem_b_list.append(torch.sigmoid(out["elem_bin_logits"].float()).cpu().numpy())

    z_spec = np.concatenate(z_spec_list, axis=0)[:n_q]
    fp_prob = np.concatenate(fp_prob_list, axis=0)[:n_q]
    elem_p = np.concatenate(elem_p_list, axis=0)[:n_q]
    elem_b = np.concatenate(elem_b_list, axis=0)[:n_q]

    true_fp = val_data["q_fp_bin"]
    inter_s = (fp_prob * true_fp).sum(axis=1)
    union_s = fp_prob.sum(axis=1) + true_fp.sum(axis=1) - inter_s
    soft_tan = float(np.mean(inter_s / (union_s + 1e-6)))

    pred_bin = (fp_prob >= 0.5).astype(np.float32)
    inter_b = (pred_bin * true_fp).sum(axis=1)
    union_b = pred_bin.sum(axis=1) + true_fp.sum(axis=1) - inter_b
    bin_tan = float(np.mean(inter_b / (union_b + 1e-6)))

    c_fp_u8 = val_data["c_fp_u8"]
    c_md_fp16 = val_data["c_md_fp16"]
    n_c = len(c_fp_u8)
    pad_c = ((n_c + batch_size - 1) // batch_size) * batch_size
    c_fp_pad = np.zeros((pad_c, c_fp_u8.shape[1]), dtype=np.uint8)
    c_md_pad = np.zeros((pad_c, c_md_fp16.shape[1]), dtype=np.float16)
    c_fp_pad[:n_c] = c_fp_u8
    c_md_pad[:n_c] = c_md_fp16

    c_z_list = []
    for st in range(0, pad_c, batch_size):
        ed = st + batch_size
        t_fp = torch.from_numpy(c_fp_pad[st:ed]).to(device)
        t_md = torch.from_numpy(c_md_pad[st:ed]).to(device)
        t_mfeat, _ = expand_mol_feat_torch(t_fp, t_md)
        cz = model.encode_molecules(t_mfeat)
        c_z_list.append(cz.cpu().numpy())
    c_z = np.concatenate(c_z_list, axis=0)[:n_c]

    c_fp = val_data["c_fp_bin"]
    c_et = val_data["c_elem_t"]
    c_eb = val_data["c_elem_b"]
    c_masses = val_data["c_masses"]

    methods = ("mass_only", "cos_only", "fp_only", "combined")
    mrr25 = {m: 0.0 for m in methods}
    top1 = {m: 0.0 for m in methods}
    rec25 = {m: 0.0 for m in methods}

    for qi in range(n_q):
        t_loc = val_data["q_true_local"][qi]
        win = val_data["q_windows"][qi]
        if t_loc < 0 or len(win) == 0:
            continue
        t_pos = int(np.flatnonzero(win == t_loc)[0])

        s_mass = -np.abs(c_masses[win] - val_data["q_masses"][qi])
        s_cos = c_z[win] @ z_spec[qi]
        inter_w = c_fp[win] @ fp_prob[qi]
        union_w = c_fp[win].sum(axis=1) + fp_prob[qi].sum() - inter_w
        s_fp = inter_w / (union_w + 1e-6)
        s_elem = -np.mean(np.abs(c_et[win] - elem_p[qi]), axis=1) - 0.5 * np.mean(
            np.abs(c_eb[win] - elem_b[qi]), axis=1
        )
        s_comb = s_cos + 0.5 * s_fp + 0.1 * s_elem

        for m, scores in zip(methods, (s_mass, s_cos, s_fp, s_comb)):
            rank = int(np.sum(scores > scores[t_pos])) + 1
            if rank == 1:
                top1[m] += 1.0
            if rank <= 25:
                rec25[m] += 1.0
                mrr25[m] += 1.0 / rank

    res: dict[str, float] = {
        "val_soft_tanimoto": soft_tan,
        "val_bin_tanimoto": bin_tan,
        "coverage_10ppm": sum(1 for t in val_data["q_true_local"] if t >= 0) / n_q,
    }
    for m in methods:
        res[f"{m}_mrr25"] = mrr25[m] / n_q
        res[f"{m}_top1"] = top1[m] / n_q
        res[f"{m}_rec25"] = rec25[m] / n_q
    return res


def sample_epoch_batches(
    n_mol: int,
    is_np: np.ndarray,
    mono_mass: np.ndarray,
    epoch_mols: int,
    batch_size: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    np_idx = np.flatnonzero(is_np == 1)
    non_idx = np.flatnonzero(is_np == 0)
    n_np = int(epoch_mols * 0.6)
    n_non = epoch_mols - n_np

    sel_np = rng.choice(np_idx, size=n_np, replace=(len(np_idx) < n_np)) if len(np_idx) > 0 else np.empty(0, dtype=np.int64)
    sel_non = rng.choice(non_idx, size=n_non, replace=(len(non_idx) < n_non)) if len(non_idx) > 0 else np.empty(0, dtype=np.int64)
    if len(sel_np) == 0 or len(sel_non) == 0:
        pool = rng.choice(np.arange(n_mol), size=epoch_mols, replace=(n_mol < epoch_mols))
    else:
        pool = np.concatenate([sel_np, sel_non])
    rng.shuffle(pool)

    half = len(pool) // 2
    rand_part = pool[:half]
    hard_part = pool[half:]

    noisy_mass = mono_mass[hard_part] + rng.normal(0.0, 2.0, size=len(hard_part))
    hard_sorted = hard_part[np.argsort(noisy_mass)]

    batches: list[np.ndarray] = []
    for part in (rand_part, hard_sorted):
        n_b = len(part) // batch_size
        for b in range(n_b):
            batches.append(part[b * batch_size : (b + 1) * batch_size])
    rng.shuffle(batches)
    return batches


def gather_batch_tensors(
    mol_ids: np.ndarray,
    fp_u8_mm: np.ndarray,
    md_fp16_mm: np.ndarray,
    elem_t_mm: np.ndarray,
    elem_b_mm: np.ndarray,
    spec_start: np.ndarray,
    spec_count: np.ndarray,
    peaks_mz_it_mm: np.ndarray,
    meta_mm: np.ndarray,
    add_arr: np.ndarray,
    plen_arr: np.ndarray,
    pol_arr: np.ndarray,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, ...]:
    b = len(mol_ids)
    b_mz_it = np.zeros((b, MAX_SPECTRA, MAX_PEAKS, 2), dtype=np.float32)
    b_meta = np.zeros((b, MAX_SPECTRA, META_DIM), dtype=np.float32)
    b_add = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    b_plen = np.zeros((b, MAX_SPECTRA), dtype=np.int64)
    b_svalid = np.zeros((b, MAX_SPECTRA), dtype=bool)

    for bi, mid in enumerate(mol_ids):
        st = int(spec_start[mid])
        cnt = int(spec_count[mid])
        k = int(rng.integers(1, min(MAX_SPECTRA, cnt) + 1))
        if cnt <= MAX_SPECTRA:
            chosen = np.arange(st, st + cnt)
            if k < cnt:
                chosen = rng.choice(chosen, size=k, replace=False)
        else:
            all_s = np.arange(st, st + cnt)
            pols = pol_arr[st : st + cnt]
            pos_s = all_s[pols > 0]
            neg_s = all_s[pols < 0]
            if k >= 2 and len(pos_s) > 0 and len(neg_s) > 0:
                c1 = int(rng.choice(pos_s))
                c2 = int(rng.choice(neg_s))
                chosen_l = [c1, c2]
                if k > 2:
                    rest = np.setdiff1d(all_s, np.array(chosen_l))
                    chosen_l.extend(int(x) for x in rng.choice(rest, size=k - 2, replace=False))
                chosen = np.array(chosen_l, dtype=np.int64)
            else:
                chosen = rng.choice(all_s, size=k, replace=False)

        n_sel = len(chosen)
        b_mz_it[bi, :n_sel] = peaks_mz_it_mm[chosen].astype(np.float32)
        b_meta[bi, :n_sel] = meta_mm[chosen].astype(np.float32)
        b_add[bi, :n_sel] = add_arr[chosen]
        b_plen[bi, :n_sel] = plen_arr[chosen]
        b_svalid[bi, :n_sel] = True

    b_fp_u8 = np.array(fp_u8_mm[mol_ids], dtype=np.uint8)
    b_md_fp16 = np.array(md_fp16_mm[mol_ids], dtype=np.float16)
    b_et = np.array(elem_t_mm[mol_ids], dtype=np.float32)
    b_eb = np.array(elem_b_mm[mol_ids], dtype=np.float32)

    return (
        torch.from_numpy(b_mz_it),
        torch.from_numpy(b_meta),
        torch.from_numpy(b_add),
        torch.from_numpy(b_plen),
        torch.from_numpy(b_svalid),
        torch.from_numpy(b_fp_u8),
        torch.from_numpy(b_md_fp16),
        torch.from_numpy(b_et),
        torch.from_numpy(b_eb),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-dir", default="/content/out")
    ap.add_argument("--device", default="auto", choices=["auto", "tpu", "cuda", "cpu"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epoch-mols", type=int, default=180000)
    ap.add_argument("--max-train-mols", type=int, default=0)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval-every", type=int, default=3)
    args = ap.parse_args()

    dev_mode = args.device
    use_xla = False
    if dev_mode == "auto":
        if hasattr(torch, "tpu") and torch.accelerator.is_available():
            dev_mode = "tpu"
        else:
            try:
                import torch_xla.core.xla_model as xm  # noqa: F401
                dev_mode = "tpu"
                use_xla = True
            except Exception:
                dev_mode = "cuda" if torch.cuda.is_available() else "cpu"

    scaler = None
    if dev_mode == "tpu":
        if hasattr(torch, "tpu") and not use_xla:
            device = torch.device("tpu")
            autocast_ctx = nullcontext
        else:
            import torch_xla.core.xla_model as xm
            device = xm.xla_device()
            autocast_ctx = lambda: torch.autocast("xla", dtype=torch.bfloat16)
            use_xla = True
    elif dev_mode == "cuda":
        device = torch.device("cuda")
        if torch.cuda.is_bf16_supported():
            autocast_ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
        else:
            autocast_ctx = lambda: torch.autocast("cuda", dtype=torch.float16)
            scaler = torch.amp.GradScaler("cuda")
    else:
        device = torch.device("cpu")
        autocast_ctx = nullcontext
    print(f"[init] Device mode={dev_mode}, device={device}", flush=True)

    cache = Path(args.cache_dir)
    with open(cache / "meta.json") as f:
        meta_info = json.load(f)
    n_mol, n_spec = int(meta_info["n_mol"]), int(meta_info["n_spec"])
    print(f"[cache] Loaded meta: n_mol={n_mol}, n_spec={n_spec}", flush=True)

    val_data = load_val_benchmark(cache)
    print(f"[val] Loaded {val_data['n_q']} Fold-0 queries, coverage@10ppm={val_data['q_true_local'] and sum(1 for t in val_data['q_true_local'] if t >= 0)/val_data['n_q']:.4f}", flush=True)

    fp_u8_mm = np.load(cache / "fp_count_u8.npy")
    md_fp16_mm = np.load(cache / "maccs_desc_fp16.npy")
    elem_t_mm = np.load(cache / "elem_target.npy")
    elem_b_mm = np.load(cache / "elem_bin.npy")
    mono_mass = np.load(cache / "mono_mass.npy")
    is_np = np.load(cache / "is_np.npy")
    spec_start = np.load(cache / "mol_spec_start.npy")
    spec_count = np.load(cache / "mol_spec_count.npy")
    peaks_mz_it_mm = np.load(cache / "peaks_mz_it_fp16.npy")
    meta_mm = np.load(cache / "meta_fp16.npy")
    add_arr = np.load(cache / "adduct_id.npy")
    plen_arr = np.load(cache / "peak_len.npy")
    pol_arr = np.load(cache / "polarity.npy")

    base_model = SpecGraphNet().to(device)
    n_params = sum(p.numel() for p in base_model.parameters())
    model: torch.nn.Module = base_model
    if dev_mode == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(base_model)
    print(f"[model] SpecGraphNet params: {n_params:,} (gpus={torch.cuda.device_count() if dev_mode == 'cuda' else 0})", flush=True)

    epoch_mols = args.max_train_mols if args.max_train_mols > 0 else min(args.epoch_mols, n_mol)
    steps_per_epoch = max(1, (epoch_mols // 2 // args.batch_size) * 2)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(0.05 * total_steps))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261123)
    best_mrr = -1.0
    history: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=1) as prefetch_ex:
        for epoch in range(1, args.epochs + 1):
            model.train()
            batches = sample_epoch_batches(n_mol, is_np, mono_mass, epoch_mols, args.batch_size, rng)
            t_ep = time.time()
            loss_acc = torch.zeros((), dtype=torch.float32, device=device)
            clip_acc = torch.zeros((), dtype=torch.float32, device=device)
            fp_acc = torch.zeros((), dtype=torch.float32, device=device)
            tan_acc = torch.zeros((), dtype=torch.float32, device=device)

            def _fetch(m_ids: np.ndarray) -> tuple[torch.Tensor, ...]:
                return gather_batch_tensors(
                    m_ids, fp_u8_mm, md_fp16_mm, elem_t_mm, elem_b_mm,
                    spec_start, spec_count, peaks_mz_it_mm, meta_mm, add_arr, plen_arr, pol_arr, rng,
                )

            fut = prefetch_ex.submit(_fetch, batches[0]) if batches else None
            for step_i in range(len(batches)):
                tensors = fut.result()
                if step_i + 1 < len(batches):
                    fut = prefetch_ex.submit(_fetch, batches[step_i + 1])

                b_mz_it, b_meta, b_add, b_plen, b_svalid, b_fp_u8, b_md_fp16, b_et, b_eb = [t.to(device) for t in tensors]
                b_peaks = expand_peaks_torch(b_mz_it, b_meta, b_plen)
                b_mfeat, b_fp = expand_mol_feat_torch(b_fp_u8, b_md_fp16)

                opt.zero_grad()
                with autocast_ctx():
                    out = model(b_peaks, b_meta, b_add, b_plen, b_svalid, b_mfeat)
                    losses = base_model.compute_losses(out, b_fp, b_et, b_eb)
                    loss = losses["total"]
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
                    if use_xla:
                        import torch_xla.core.xla_model as xm
                        xm.optimizer_step(opt, barrier=True)
                    else:
                        opt.step()
                sched.step()

                loss_acc = loss_acc + loss.detach().float()
                clip_acc = clip_acc + losses["clip"].detach().float()
                fp_acc = fp_acc + losses["fp"].detach().float()
                tan_acc = tan_acc + losses["fp_tan"].detach().float()

            if dev_mode == "tpu" and not use_xla:
                torch.accelerator.synchronize()
            loss_val = float(loss_acc.cpu().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite epoch loss at epoch {epoch}: {loss_val}")

            dt = time.time() - t_ep
            n_b = max(1, len(batches))
            rec: dict[str, Any] = {
                "epoch": epoch,
                "steps": len(batches),
                "sec": round(dt, 2),
                "steps_per_sec": round(len(batches) / max(dt, 1e-6), 2),
                "train_loss": round(loss_val / n_b, 4),
                "train_clip": round(float(clip_acc.cpu().item()) / n_b, 4),
                "train_fp": round(float(fp_acc.cpu().item()) / n_b, 4),
                "train_soft_tan": round(float(tan_acc.cpu().item()) / n_b, 4),
            }

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                val_metrics = evaluate_benchmark(base_model, val_data, device, batch_size=args.batch_size)
                rec.update({k: round(v, 4) for k, v in val_metrics.items()})
                if val_metrics["combined_mrr25"] > best_mrr:
                    best_mrr = val_metrics["combined_mrr25"]
                    fp16_sd = {k: v.detach().cpu().half() for k, v in base_model.state_dict().items()}
                    torch.save({"epoch": epoch, "val_metrics": val_metrics, "state_dict": fp16_sd}, out_dir / "specgraphnet_v1_fold0.pt")

            history.append(rec)
            print(f"[epoch {epoch}/{args.epochs}] {json.dumps(rec)}", flush=True)

    with open(out_dir / "specgraphnet_v1_eval.json", "w") as f:
        json.dump({"best_combined_mrr25": best_mrr, "history": history}, f, indent=2)
    print(f"[done] Best combined_mrr25={best_mrr:.4f}", flush=True)


if __name__ == "__main__":
    main()
