# Public demonstration artifacts: casmi26-rt-np

This version is an interface and execution demonstration. The original competition-trained weights are not included. It is not a reproduction package for the 0.494 leaderboard result and has no claimed leaderboard score.

Model loaders, file names, tensor dimensions, candidate tables and upstream public assets are retained for compatibility. Private learned parameters are replaced with initialized demo weights (the joint ranker uses a synthetic fit). Self-tests validate this demo version only.

PX reference scores embedded in notebooks must correspond to this demonstration version; updated fixtures are included in this dataset.

Original license and upstream source notices continue to apply to the corresponding files.

---

RT: a spectrum / structure dual encoder (rt_best.pt) trained on the competition training spectra with same-formula
database structures as negatives, plus the natural-product candidate table it ranks (npdb_np.parquet: COCONUT 2026-11,
CC0; LIPID MAPS LMSD 2026-11-01, CC BY 4.0; HMDB 5.0, free for non-commercial use - cite HMDB) and its adduct codes.
