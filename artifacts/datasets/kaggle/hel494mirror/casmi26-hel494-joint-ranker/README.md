# Public demonstration artifacts: casmi26-joint-ranker

This version is an interface and execution demonstration. The original competition-trained weights are not included. It is not a reproduction package for the 0.494 leaderboard result and has no claimed leaderboard score.

Model loaders, file names, tensor dimensions, candidate tables and upstream public assets are retained for compatibility. Private learned parameters are replaced with initialized demo weights (the joint ranker uses a synthetic fit). Self-tests validate this demo version only.

PX reference scores embedded in notebooks must correspond to this demonstration version; updated fixtures are included in this dataset.

Original license and upstream source notices continue to apply to the corresponding files.

---

Joint ranker for CASMI 2026 CV-JOINT (heliosli): a LightGBM lambdarank model (joint_scn.txt; feature list in
joint_scn.json) that orders all same-formula candidates of a molecule (PubChem tier + natural-product table) from the
fold-safe FPNet score (dmitriigluzdov/casmi26-fold-safe-fpnet, model 0), the pipeline-style channel score
z(FPNet) + 0.25 x documentation, the RT retrieval score (heliosli/casmi26-rt-np) and natural-product membership. Fitted
on competition training structures that neither RT nor FPNet model 0 had seen. The FPNet checkpoint and fingerprint bit
list are by Dmitrii Gluzdov / Ahmed Berat Ozer under the competition data terms (non-commercial, attribution).
