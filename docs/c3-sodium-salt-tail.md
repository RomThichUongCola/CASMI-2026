# Class-3 sodium-salt tail rescue

Ngay do: 2026-11-12.

Trang thai: candidate-coverage improvement da do offline; chua submit.

## 1. Van de

Hai nguon loi Class-3 khac nhau da bi tron lan trong cac thi nghiem truoc:

1. **Candidate generation/ranking**: dung structure khong nam trong danh sach.
2. **Formula-conditioned blind spot**: muoi natri co the dung precursor mass
   nhung khong xuat hien trong top formula vi formula channel chu yeu hoc
   phan tu trung hoa, mot component.

Tren 31-case proxy, ba ca nam trong nhom thu hai:

| Molecule | Truth formula | Neutral mass | Formula rank |
|---|---|---:|---:|
| `c3p027` | `C19H27NaO5S` | 390.1484 | ngoai top-25 |
| `c3p028` | `C22H28ClNaO6` | 446.1479 | ngoai top-25 |
| `c3p029` | `C24H29NaO5` | 420.1920 | ngoai top-25 |

Ca ba structure deu co trong COCONUT. Day la candidate coverage gap, khong
phai loi reranker.

## 2. Rule

Chi sua tail cua danh sach:

- giu nguyen va khong doi thu tu rank 1-19;
- chi xet structure co dung mot nguyen tu `Na` trong molecular formula;
- exact mass cua structure phai cach neutral mass query khong qua `2 ppm`;
- dedup bang tautomer-standardized InChIKey14;
- chen toi da hai structure;
- giu cac candidate goc con lai theo thu tu cu den slot 25;
- query mass duoc tinh tu `precursor_mz` va adduct, khong doc evaluator
  `neutral_mass`.

`2 ppm` duoc chon sau khi 1.5 ppm khong them hit nao, con 2 ppm them ba hit
proxy va van no-op tren MassBank/timsTOF. Cau hinh 3 ppm khong them hit so voi
2 ppm.

## 3. Candidate pool

Nguon: COCONUT CSV snapshot `2026-11`, 738.793 structure.

Build:

- 1.822 row co chuoi `Na` trong formula;
- giu formula co dung mot `Na`;
- kiem tra exact mass supplied va formula-derived mass trong 2 ppm;
- dedup InChIKey14;
- ket qua: **1.145 structure**.

Manifest ghi source SHA-256, output SHA-256, license, filter va row count.

Artifact:

- `artifacts/datasets/kaggle/c3_salt_candidates/salt_candidates.parquet`
- `artifacts/datasets/kaggle/c3_salt_candidates/salt_candidates_manifest.json`
- `kaggle/c3-salt-candidates/`

## 4. Ket qua

### Class-3 proxy end-to-end export

| Metric | Baseline | Salt-tail | Delta |
|---|---:|---:|---:|
| Recall@25 | `5/31` | `8/31` | `+3 hit` |
| Coverage | `0.16129` | `0.25806` | `+0.09677` |
| Top-1 | `0.03226` | `0.03226` | `0` |
| MRR@25 | `0.057943` | `0.062705` | `+0.004762` |

Paired bootstrap 50.000 lan:

- delta `+0.0047619`;
- 95% CI `[0.0000, +0.0110]`;
- `P(better) = 0.9573`;
- `lost_hits = 0`;
- `prefix_changed = 0`.

Ba truth moi vao rank `20`, `20`, `21`. `c3p029` co hai sodium-salt
candidate cung mass window; truth vao rank 21 sau mot false candidate.

### Key-disjoint checks

| Split | Queries | Baseline hit | Salt-tail hit | MRR delta | Lost hit |
|---|---:|---:|---:|---:|---:|
| MassBank A | 64 | 15 | 15 | 0 | 0 |
| MassBank B | 64 | 13 | 13 | 0 | 0 |
| timsTOF seed 0 | 192 | 31 | 31 | 0 | 0 |
| timsTOF seed 1 | 192 | 13 | 13 | 0 | 0 |
| timsTOF seed 2 | 192 | 21 | 21 | 0 | 0 |

Seed 2 co mot sodium-salt candidate hop le trong mass window nhung khong doi
rank cua bat ky hit nao.

## 5. Ket luan

Day la mot **coverage fix co che ro rang**, khong phai mot hidden-test gain.
No khong sua cac Class-3 case khong phai muoi natri; proxy van thieu 23/31
structure.

Rule nen duoc giu nhu mot lop tail-only doc lap. Khong nen tang `preserve_top`
len, khong dua sodium candidate vao top-1/2/3, va khong dung no de thay the
generator hoac reranker.

Public leaderboard in ba chu so va mot molecule xap xi `0.008`, nen rieng rule
nay kho co the hien tren public split. Chi submit khi:

1. compact dataset da duoc publish va attach;
2. end-to-end Kaggle smoke xac nhan `candidate_audit` cho thay tail update;
3. khong co top-19 change;
4. no duoc dat canh mot cai thien Class-3 khac, hoac co du salt case de ky
   vong score move.

## 6. Tai lap

```bash
.venv/bin/python scripts/build_c3_salt_pool.py
.venv/bin/python scripts/eval_c3_salt_injection.py
.venv/bin/python scripts/build_c3_salt_variant.py
```

Overlay:

- `kaggle/overlays/c3_salt_tail.py`
- `kaggle/fork-c3salt-487/`

Evaluator report:

- `artifacts/c3_salt_injection_report.json`

Reproduce tests:

```bash
.venv/bin/python -m unittest \
  tests.test_salt_injection \
  tests.test_build_c3_salt_pool \
  tests.test_eval_c3_salt_injection \
  tests.test_overlay_c3_salt_tail \
  tests.test_build_c3_salt_variant
```
