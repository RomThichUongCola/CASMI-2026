#!/usr/bin/env python
"""Sinh plan archive scripts/ cho Task 5 (reorg hai tốc độ CASMI-2026)."""
from __future__ import annotations

import pathlib

ROOT = pathlib.Path("/var/home/nguyenhuucong/ExtendStorage/PycharmProjects/CASMI-2026")
SCRIPTS = ROOT / "scripts"

LIVING_TO_EXPERIMENTS = {
    "finetune_glacier_infonce": "experiments/glacier",
    "eval_glacier_ft_400": "experiments/glacier",
    "finetune_iceberg_infonce": "experiments/iceberg",
    "eval_iceberg_ft_400": "experiments/iceberg",
    "finetune_h20_5fold_head": "experiments/h20_stacker",
    "finetune_h20_bincos": "experiments/h20_stacker",
    "finetune_h20_contrastive_f14": "experiments/h20_stacker",
    "finetune_h20_contrastive_head": "experiments/h20_stacker",
    "finetune_h20_fast": "experiments/h20_stacker",
    "eval_h20_400": "experiments/h20_stacker",
    "eval_h20_5fold_contr_vast": "experiments/h20_stacker",
    "train_dreams_gine": "experiments/dreams_gine",
    "train_dreams_gine_v2": "experiments/dreams_gine",
    "train_dreams_gine_v3": "experiments/dreams_gine",
    "train_c3_crossmass_blind": "experiments/c3_crossmass",
    "score_h21_101_200": "experiments/h21_score",
    "score_h21_neggl_and_100": "experiments/h21_score",
    "score_h21_vast": "experiments/h21_score",
    "submit_loop_5x": "experiments/submit_ops",
}

KEEP_IN_SCRIPTS_LIVING = {
    "_c2_funnel_audit", "_fclc_gate_run", "_fclc_gate_score", "_h17_gate_prep",
    "_h17_gate_run", "_h17_gate_score", "_h17_offline_gate", "_smoke_h17_900",
    "_smoke_h17_local", "_test_class3_rig",
    "build_phase_h17_notebook", "phase_fclc_overlay", "phase_h17_overlay",
    "build_local_val_4k", "build_smoke_h21b",
    "build_h20d_notebook", "build_h21_clean_notebook", "build_h21b_clean_notebook",
    "build_h22_meta_notebook",
}

NAMED_IN_CLAUDE_MD = {
    "build_submission_notebook", "build_variant_notebook", "build_p2s_variant",
    "build_holdout", "compare_holdout", "prepare_gen_train", "train_gen_bf16",
    "eval_gen_class3", "dreams_embed", "build_timstof_holdout_keys",
    "eval_c3_dreams_ensemble", "eval_timstof_analog_editing",
    "merge_c3_gallery_channels", "eval_c3_external_fragment_channel",
    "eval_msbuddy_formula", "gate_c3_conditioning", "probe_c3_cfg",
    "probe_c3_oracle_fp", "train_copy_edit", "probe_copy_edit_parent",
    "mine_fragment_vocabulary", "eval_c2_candidate_union",
    "train_c2_ltr_ranker", "eval_mass_rank_prior", "build_c2_timstof_dev",
    "build_massbank_class3_split", "class3_rig", "prepare_fraghub_train",
    "train_marlin_fp_head", "train_spectrum_fp_predictor",
    "eval_spectrum_fp_predictor", "eval_timstof_fp_rerank",
    "eval_massbank_fp_rerank", "train_dreams_adapter", "eval_c3_edit_selector",
    "submit_loop", "build_phase_h13_notebook", "phase_h13_overlay",
    "phase_h8_overlay", "phase_h9_overlay", "phase_h11_overlay",
    "train_mol2spec_dualmode", "train_neg_glacier",
    "train_pos_glacier_v1_entropy", "train_pos_glacier_v2_physfix",
    "train_pos_glacier_v3_ext", "eval_pos_generalization_suite",
    "train_c3_dreams_crossmass_adapter", "train_c3_dreams_crossmass_adapter_v2",
    "train_c3_formula_reranker", "train_listwise_reranker_oof",
    "build_listwise_features", "train_c3_crossmass_blind",
}

def classify(name: str):
    if name in LIVING_TO_EXPERIMENTS:
        return LIVING_TO_EXPERIMENTS[name]
    if name in KEEP_IN_SCRIPTS_LIVING or name in NAMED_IN_CLAUDE_MD:
        return None
    if name.startswith("bench_"):
        return "archive/bench"
    if name.startswith(("audit_", "adversarial_")):
        return "archive/audit"
    if name.startswith(("_h17_", "_fclc_", "_smoke", "_test_")):
        return "archive/gates"
    if name.startswith("train_"):
        return "archive/train_old"
    if name.startswith(("eval_", "score_")):
        return "archive/eval_old"
    if name.startswith(("build_", "phase_")):
        return "archive/build_old"
    return "archive/misc"

def main() -> None:
    plan = []
    for p in sorted(SCRIPTS.glob("*.py")):
        name = p.stem
        dest = classify(name)
        if dest is None:
            continue
        plan.append(f"{name}.py\t{dest}")
    out = ROOT / "scripts" / "archive_plan.txt"
    out.write_text("\n".join(plan) + "\n")
    print(f"{len(plan)} entries -> {out}")

if __name__ == "__main__":
    main()
