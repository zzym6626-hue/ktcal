# Training and selection provenance

**Protocol correction:** these historical scores/selection histories include repeated padding. The two 3ET HDF5 packings contain the same recordings, not independent splits. See [the corrected evaluation protocol](../../../EVALUATION_3ET.md). Legacy `holdout_used` metadata refers to a filename restriction and does not establish independence.

The inference code is the clean, portable implementation in `models/local_refinement.py`, `ktcal_paper/image_refinement.py`, and `scripts/evaluate_3et.py`.
The two `*_training_original.py` files here are historical experiment snapshots with original machine paths, not a portable training CLI. They are not imported by production inference.

Both heads were fitted on all 2,608 x 100 training frames from `train_aug.h5`, using prediction-centered 33x33 patches from t-1,t,t+1 and no cross-sequence context.
The original STNet and matcher weights were frozen. Training centers were the frozen STNet's 10-view soft/median predictions, jittered uniformly by up to 3 pixels with half the centers left unjittered.
Inputs were log1p of the stored nonnegative events, rounded to float16 patch precision and used as float32 network inputs.
Only training labels were used for gradient updates. Validation was used for checkpoint/configuration selection.

- CNN: seed42, AdamW lr2e-4, weight decay1e-3, batch256, 12 epochs; selected epoch3. Smooth-L1 coordinate loss plus .005 squared correction penalty. Bounded offsets: 8*tanh.
- Heatmap: seed42, AdamW, cosine lr3e-4 to2e-5, weight decay1e-3, batch256, 8 epochs; selected epoch7. Coordinate loss plus .005 correction penalty and .05 Gaussian-target heatmap cross-entropy (target sigma1.5). The output uses expectation over the 33x33 heatmap with a fixed centered sigma6 prior.

The original training selection scored the CNN at full correction and the heatmap at half correction, followed by MA7.
Subsequent validation experiments selected post-tracker application, the .5 heatmap/.25 CNN blend, median15, and Gaussian sigma2.
JSON histories and screening tables are retained rather than claiming an independent test gain.
`weights/3et/refinement_manifest.json` ties the published inference weights to the original selected checkpoints by SHA256.
