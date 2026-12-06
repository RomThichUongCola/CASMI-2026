---
title: Never train models on Kaggle (Colab V5E1/V6E1/L4 only)
author: Nguyenhuucong
date: 2026-11-26
branch: main
id: l-b079dd79
scope: repo
status: active
src: agent
---

## Decided
- Updated `AGENTS.md` (`Workspace, Colab & Compute Rules`): **NEVER train models on Kaggle** (even when Colab TPU `V5E1` / GPU `L4` is unavailable — wait and report to the user instead). Kaggle is strictly for competition inference/submission notebooks and lightweight CPU cache prep only.
