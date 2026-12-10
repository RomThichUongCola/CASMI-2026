# Kaggle external data research for CASMI 2026

Ngay kiem tra: 2026-11-11.

Tai lieu nay tra loi ba cau hoi cho Class 2/3:

1. Nhung external dataset nao duoc ban to chuc cho phep?
2. Dataset nao that su phu hop voi model hien tai, sau khi loai train va
   evaluation key?
3. Neu phu hop, train them co tao ra gain downstream khong?

Moi ket luan duoi day la ket qua offline. Khong con so nao duoc coi la hidden
test gain.

## 1. Ket luan ngan

1. **Khong train them mot generator chi vi dataset moi la open.** Open MS/MS
   co 3.353 dong novel sau khi can bang, nhung chi co 0 dong timsTOF; matched
   BF16 control/external cho thay val Tanimoto va MRR timsTOF deu khong tot hon.
   Quyet dinh: khong tich hop checkpoint nay vao submission.
2. **MassBank retrieval chi la mot phep do upper bound co leakage.** No tim
   thay exact spectrum cua chinh cac query MassBank trong proxy, nen proxy
   tang rat manh; tren timsTOF seed 0 khong co match cosine >= 0.5.
3. **Candidate-only pools co the tang coverage nhung khong tao supervision.**
   Hop COCONUT 494.774 + PubChemLite 347.250 + LOTUS 149.983 +
   ChEBI/LMSD 98.433 co 5/31 exact key cua proxy trong cua so 10 ppm. Tuy
   nhien candidate trung vi tang tu 63 len 81 moi query, va khong co
   spectrum-structure pairs de train generator.
4. **Khong co dataset moi nao du dieu kien de bien Class 3 thanh mot bai
   toan retrieval de dang.** Cac pool chi giup candidate coverage; nut that
   van la sinh/ranking structure. `np_knowledge` co 1.384 pho ngoai train
   nhung chi con 165 dong/114 key sau exclusion, qua nho de train.
5. **Khong dua intermediate data vao submission neu khong co generator code.**
   Ban to chuc da tra loi ro rang ve reproducibility trong topic 753662,
   756893 va 748882.

## 2. Ruling cua ban to chuc

| Topic | Ket luan | He qua cho repo |
|---|---|---|
| [741359](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741359) | External data phai open, free, publicly available va equally accessible; open-source data co non-commercial terms duoc chap nhan sau clarification | CC BY-NC duoc dung, nhung phai giu attribution va khong duoc dua vao artifact dong kin |
| [750330](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/750330) | CC BY-NC/NC-SA duoc phep; proprietary data va NIST bi cam | Khong dung NIST, NIST-derived spectra, hay weight derived tu NIST |
| [748270](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748270) | Bang tong hop cac nguon duoc chap nhan: train, MassSpecGym, GLACIER/ICEBERG, DreaMS, GNPS/MassBank/MoNA moi, Enveda-180, PubChem, COCONUT | Danh sach nay la diem tham chieu, nhung van phai audit per-record provenance |
| [745228](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/745228) | Release moi cua GNPS/MassBank/MoNA duoc dung; CC BY-SA duoc chap nhan | Co the dung record CC0/CC BY/CC BY-SA; loai record NIST/HMDB-derived |
| [756064](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756064) | COCONUT, ChEBI, LIPID MAPS, NPAtlas duoc phep; visible test la placeholder | Candidate pool tu cac nguon nay duoc phep; khong suy ra hidden label tu test placeholder |
| [757309](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/757309) | Candidate index tu PubChem/COCONUT va computed search features duoc phep, mien la provenance ro rang | Co the dung structure index, nhung phai giu source version/hash |
| [753662](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/753662) | Intermediate data/model phai reproducible; thieu generator code co the bi disqualify | Khong ship ranker table/weights khong co code tao ra chung |
| [756893](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756893) | Load mot intermediate artifact ma khong reproduce duoc thi khong reproducible | Phai co script, source pin va checksum |
| [748882](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/748882) | Third-party weights thieu training code/data khong duoc dung | DreaMS/checkpoint chi duoc dung khi provenance duoc chap nhan; NIST-derived bi loai |
| [756504](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756504) | Public pipeline 0.313; validation phai hide spectrum theo scorer key va cross-instrument; loi chinh la cung-formula isomers | Dung lam huong validation, khong phai bang chung cho candidate pool hay NIST |
| [755965](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/755965) | Co S3 mirror cho Enveda-180, COCONUT, LOTUS, MassBank open va GNPS | Mirror phai duoc doi chieu checksum voi upstream; cite upstream, khong cite mirror nhu nguon goc |
| [756741](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/756741) | Data volume co the quan trong hon architecture; forward model chua du de giai isomer | Uu tien them du lieu experimental dung domain, khong chi them candidate structure |

**Khong duoc dung:** NIST, NIST-derived spectra, NIST-trained weights, du lieu
proprietary, va bat ky artifact nao khong truy duoc ve source/generator code.

## 3. Dataset da audit

### 3.1 Paired spectra

| Dataset | ID | Rows | Key/coverage | License | SHA-256 file chinh | Ket luan |
|---|---|---:|---|---|---|---|
| `sergiomalv/casmi-open-msms-spectra` | 12432641 | 421.671 | 60.517 raw key; 60.377 canonical key | CC BY-SA 4.0 aggregate; per-row CC0/BY/BY-SA/DL-DE | `11b2cb81622205146eaffe4203aa2b12d8654d44a9023f4fb555cbf90086e131` | Thu marginal, reject for timsTOF submission |
| `samartalwar/casmi-2026-spectral-library-massbankharmonized` | 12067949 | 139.744 | 18.316 canonical structure key | mixed CC; aggregate CC BY-NC-SA 4.0; no ND | `6ebb46b32ddd344d988c3bdb90e7160d4ce46e6d0b900a1217607aa2234c9477` | Retrieval proxy only; not training |
| `markbarney/casmi26-massbank-open-202611` | 13226279 | 68.700 | khoang 7.7k key; phan lon da co trong train | CC0 / CC BY 4.0 | `5b7f168cb4ef4162cf6ec7bb8884f4b8d9dcbbac5c28fd6d2b6bc29f0e16a06f` | Too little marginal coverage |
| `egehseyinca/enveda180-casmi26-reference-ccby4` | 12646423 | 730.252 | 166.777 reference key; 3.717 alias identity | CC BY 4.0 | `37b8f37c5f5f536ed804d4d0456e20f183fa32388f30ae1c1712928471146069` | Must exclude evaluation overlap; already covered by Enveda audit |
| `dmitriigluzdov/casmi26-natural-product-knowledge-table` | 12286675 | 1.384 external spectra | 782 key; 114 key/165 row novel | compilation: NC with attribution; spectra CC0/CC BY | `e75558832935f28e85a5419022c4cfba4d0d4b49f1063544c317c8ae61c2ac41` | Too small; no proxy hit |

Open MS/MS co 3.353 dong generator sau khi can bang va 1.663 key. Instrument
trong phan novel: 2.606 Orbitrap, 670 QTOF, 65 Other, 12 IonTrap, **0
timsTOF**. Day la domain mismatch chinh, khong phai loi optimization.

MassBank harmonized co 11 identity overlap voi Class-3 proxy; 9 key qua cua so
10 ppm neu dung `calc_mass`. Sau khi loai train, MassBank cu va evaluation
union, build generator chi con 24 dong / 8 key. No khong du de train.

MassBank Open November co 68.700 pho, 63.021 record CC BY va 5.679 record CC0.
Phan novel sau khi loai train va evaluation chi con vai tram key theo audit
canonicalization; day la bien marginal, khong phai mot nguon moi.

Enveda references co 584.969 dong / 133.505 key trung evaluation union. Khong
duoc dua thang vao train; phai loai key truoc. Enveda novel da duoc chay trong
mot thi nghiem marginal rieng va khong chuyen duoc sang proxy.

Natural-product knowledge table co 84 candidate structure moi khong nam trong
COCONUT/LOTUS/NPAtlas/public pool va 1.384 pho ngoai train. Sau exclusion:
165 dong / 114 key. No co 0 identity overlap voi Class-3 proxy, nen khong the
tao exact hit tren proxy; khong du lon de bien doi ket luan generator.

### 3.2 Candidate-only structures

Cac pool nay khong co spectrum-structure pairs. Chung chi co the lam candidate
pool hoac prior:

| Pool | Kaggle ID | Rows | License | SHA-256 |
|---|---:|---:|---|---|
| COCONUT Kaggle | 12919217 | 494.774 | CC BY 4.0 | `37ef90f0205c3e8947161a023485f21e68a4688928cac916167f0d0c28bfa0a7` |
| PubChemLite | 12968590 | 347.250 | CC BY 4.0 | `186daa1e6fa89f08bfafec4b76580e968b742578eea508a79850b0cd715fabe5` |
| LOTUS | 13006941 | 149.983 | CC0 1.0 | `7684b51f72a2d4c073a8d2435fff14cce0a0e7364ac7904101b8f93990f0ac2f` |
| ChEBI + LIPID MAPS | 12431882 | 98.433 | CC BY 4.0 | `6bef7106d640ed370046e79d67b86932ba26da3a3632e6901e3b040fad56aa88` |

Audit `scripts/audit_kaggle_candidate_pools.py` tao
`artifacts/kaggle_research/kaggle_candidate_pool_audit.json`:

| Tap | Key | Exact truth trong 10 ppm | Median candidate/query |
|---|---:|---:|---:|
| Pool hien tai | 710.701 | 0/31 | 63 |
| COCONUT | 494.774 | 2/31 | 43 |
| PubChemLite | 347.250 | 3/31 | 11 |
| LOTUS | 149.983 | 0/31 | 7 |
| ChEBI/LMSD | 98.433 | 0/31 | 4 |
| Union external | 926.435 | 5/31 | 63 |
| Current + external | 1.164.869 | 5/31 | 81 |

Con so 5/31 la coverage, khong phai MRR. Candidate-only pool khong tu dong
dua candidate dung vao top 25; can mot ranker tot hon. Trong 5 identity do,
3 da co trong frozen candidate list; 2 identity moi khong nam trong top-5
msbuddy formula. Khi them 867 external candidate vao 24 query va rerank bang
checkpoint `spectrum_fp_massbank_splitAB_v1`, khong co truth external moi vao
top-25 va coverage proxy giam tu `5/31` xuong `3-4/31`. Biet rang candidate
volume tang tu 63 len 81 moi query, mot ranker khong du tin cay se lam hong
ranking nhieu hon la giup.

### 3.3 Validation-only resources

- `dmitriigluzdov/casmi26-identity-disjoint-validation-folds` (ID 12285378)
  co identity/scaffold folds va build script. Dung de do, khong dung de train
  candidate/ranker trong khi validation key van nam trong pool.
- `dmitriigluzdov/casmi26-natural-product-panel-benchmark` (ID 12288074) lay
  250 Enveda natural products tu train va da duoc dung de chon threshold.
  Chi dung nhu panel tuning; khong duoc coi la hidden-test proxy moi.

## 4. Thi nghiem MassBank retrieval

Protocol:

- neutral mass window 10 ppm;
- cosine tren sqrt-intensity, 10 ppm peak tolerance;
- toi thieu 4 matched peaks;
- chen exact library match vao candidate list tai cac vi tri 1, 2, 3.

Class-3 proxy:

| Rule | Coverage | Top-1 | MRR@25 |
|---|---:|---:|---:|
| Frozen candidates | 5/31 | 1/31 | 0,0579 |
| Library insertion, cosine >= 0.5 | 14/31 | 10/31 | 0,3483 |
| Library insertion, cosine >= 0.8 | 13/31 | 9/31 | 0,3160 |
| Library insertion, cosine >= 0.9 | 13/31 | 9/31 | 0,3160 |

Nhin tuong nhu rat manh, nhung proxy chua chinh cac record MassBank. Day la
self-retrieval/leakage, khong phai generalization. Tren timsTOF seed 0,
khong co library match cosine >= 0.5; chi mot candidate dat 0,273. Overlay
khong doi generated hoac mixed candidate list.

Artifact:

- `artifacts/kaggle_research/massbank_harmonized_retrieval.json`
- `artifacts/kaggle_research/massbank_harmonized_timstof_overlay.json`
- `artifacts/kaggle_research/kaggle_candidate_pool_audit.json`
- `artifacts/kaggle_research/np_knowledge_audit.json`
- `artifacts/kaggle_research/kaggle_candidate_pool_rerank.json`

## 5. Thi nghiem marginal training voi Open MS/MS

### Data build

Open MS/MS sau khi loai train, MassBank cu va evaluation key:

- 5.221 dong / 1.663 key luc build;
- sau buoc can bang con 3.353 dong / 1.663 key, file hien tai:
  `artifacts/gen_train_open_msms_novel.parquet`;
- 2.606 Orbitrap, 670 QTOF, 65 Other, 12 IonTrap, 0 timsTOF.

Hai nhanh matched:

- control: MassBank train khong external;
- external: control + Open MS/MS.

Ca hai dung cung seed, BF16, RTX 3060, gioi han VRAM 2 GiB; VRAM peak 0,084
GiB. Validation Tanimoto chi la diagnostic, khong dung de chon model.

### Ket qua

Validation soft Tanimoto:

| Run | Best validation Tanimoto |
|---|---:|
| Control | 0,29694 |
| External | 0,28652 |

Downstream tai threshold 0,3:

| Tap | Baseline MRR | Control MRR | External MRR | External - control, bootstrap 95% CI |
|---|---:|---:|---:|---:|
| MassBank A | 0,11122 | 0,10252 | 0,10564 | +0,00313 `[-0,02565, +0,03980]` |
| MassBank B | 0,10301 | 0,11525 | 0,12307 | +0,00781 `[-0,00990, +0,03542]` |
| Class-3 proxy | 0,05794 | 0,04605 | 0,07108 | +0,02503 `[-0,00017, +0,07441]` |
| timsTOF seed 0 generated | 0,08067 | 0,06496 | 0,05662 | -0,00834 `[-0,02176, +0,00597]` |
| timsTOF seed 1 generated | 0,03929 | 0,03673 | 0,02949 | -0,00724 `[-0,01691, -0,00039]` |

Mixed candidate lists also lose:

| Tap | Control MRR | External MRR | External - control |
|---|---:|---:|---:|
| timsTOF seed 0 mixed | 0,03267 | 0,02835 | -0,00432 |
| timsTOF seed 1 mixed | 0,01607 | 0,01306 | -0,00302 |

Proxy tang nhe va CI chua vuot 0; timsTOF lai giam. Vi vay khong duoc chon
checkpoint dua tren proxy hay validation loss.

Artifact:

- `artifacts/kaggle_research/marginal_training_summary.json`
- `artifacts/kaggle_research/eval_*_generated.json`
- `artifacts/kaggle_research/eval_*_mixed.json`
- `artifacts/spectrum_fp_massbank_control_marginal_v1/`
- `artifacts/spectrum_fp_massbank_openmsms_marginal_v1/`

## 6. Quyet dinh va dieu kien revisit

**Quyet dinh hien tai:**

- Khong train them tu Open MS/MS, np_knowledge, MassBank open hay candidate
  pools de thay checkpoint trong submission timsTOF.
- Khong dung MassBank exact-match overlay nhu mot submission rule.
- Khong train tren Enveda/MassBank/COCONUT khi chua loai
  `artifacts/external_training_exclude_keys.parquet`.
- Khong mang candidate-only pool vao submission chi vi no tang coverage.
- `kaggle/fork-libmatch` dang doc truc tiep `public_spectra.parquet` de chen
  exact library match. Khong chon bien the nay lam submission cho den khi co
  source/version/checksum ro rang va no khong lam giam MRR tren ca hai
  timsTOF holdout. Hien tai no khong phai mot ket qua da duoc xac nhan.

**Chi revisit khi co du ca bon dieu kien:**

1. Dataset co paired spectra trong domain gan timsTOF/QTOF, khong chi
   structure-only.
2. Co source version, license, checksum va generator code de tai lap.
3. Evaluation key duoc loai khoi training; validation la identity/query
   disjoint, khong chi split row ngau nhien.
4. Downstream MRR/Recall@25 tren ca hai timsTOF seed va mixed list khong am,
   voi paired CI duoc bao cao.

## 7. Lenh tai lap

```bash
export KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token_289)
kaggle competitions topics list \
  -c enveda-CASMI26-molecule-id-mass-spectra --csv
kaggle competitions topics show \
  enveda-CASMI26-molecule-id-mass-spectra 756504

.venv/bin/python scripts/audit_kaggle_candidate_pools.py
.venv/bin/python scripts/eval_kaggle_candidate_pool_rerank.py
.venv/bin/python -m unittest discover -s tests -p 'test_*.py'
git diff --check
```

Metadata cua dataset duoc luu trong
`artifacts/kaggle_research/dataset_metadata/`. Khong co file hidden label,
khong co NIST, va khong co artifact nao duoc dua vao submission chi dua tren
ket qua cua tai lieu nay.
