---
title: Always use project .venv/bin/python instead of global python
author: Nguyenhuucong
date: 2026-11-25
branch: main
id: l-1bbe8880
scope: repo
status: active
src: agent
---

## Decided
- Always run project Python via `uv` (`uv run python ...`) or `pixi` (`pixi run python ...`) — or the `uv`/`pixi`-managed `.venv/bin/python` (Python 3.12.13) — for local scripts, checks, and tooling in `CASMI-2026`, with `PYTHONPATH=src` when importing `casmi.*`.
- Never invoke global `python` or `python3`.
