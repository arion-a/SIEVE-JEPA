# Separating individual variables from learned representations

Code for the technical report. Two ways to split a frozen encoder's embedding into one block (or coordinate) per variable, with no reconstruction and no retraining of the encoder.

| Method | Idea | Needs | Core file |
|---|---|---|---|
| **matched pairs** | pairs of states that share one variable; the extra change when that variable is redrawn is its spectrum `S_k = V_full - V_frozen(k)` | the ability to form matched pairs (known, supplied or estimated) | `src/matched_pairs_core.py` |
| **time scales** | variables that change at different speeds are separated by jointly diagonalising lag-difference matrices | sequences in which the variables move at different speeds | `src/lagband.py`, `src/bandloss_eval.py` (`joint_rotation`) |

DSReg (dependency footprints) is vendored read-only in `third_party/` (MIT, see `third_party/SOURCE.md`) and used as the comparison.

To run the checks in the browser without installing anything, open `notebooks/reproduce_colab.ipynb` in Google Colab .
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arion-a/SIEVE-JEPA/blob/main/notebooks/reproduce_colab.ipynb)

## Layout
- `src/matched_pairs_core.py` pure functions: pair samplers, second moments, `S_k`, rank rules, noise floor. Tests in `tests/test_matched_pairs_core.py`.
- Discrete benchmarks (Shapes3D, PickCube): `run_discrete.py`, `run_shapes3d.py`, `summarize.py`, `discrete_encoders.py` (random CNN, AE, beta-VAE, LeJEPA, DINOv2), `vjepa_encoder.py`, `sieve_core.py`, `data.py`, `compare_dsreg_pickcube.py`, `control_shuffle.py`.
- Moving-disc clips (continuous variables): simulators `clips_continuous.py`, `clips_dynamic.py`, `clips_hires.py`; encoders `clip_encoders.py`, `hand_encoder.py` (uses `flow_velocity.py`), `pretrained.py`, `train_clip_encoder.py`; `compare_dsreg_clips.py`, `counted_rank_clips.py`, `head_to_head.py`, `pixel_estimated_pairs.py` (pairs estimated from pixels), `panel.py`, `eval_utils.py`.
- 3DIdent: `benchmark_3dident.py`.
- Time scales: `lagband.py`, `lagband_synthetic.py`, `lagband_sweep.py` (K sweep), `footprint_vs_speed.py` (DSReg vs joint diagonalisation, 2x2), `bandloss_eval.py`.
- Baselines used for comparison: `regression_baseline.py` (cross-fit polynomial regression on variable values), `perturbation_baseline.py`.

## Setup
Python 3.10+, `pip install -r requirements.txt`. Run every command from this folder. Scripts import `paths.py`, which puts `src/` and `third_party/` on the path; checkpoints go to `checkpoints/`, results to `results/`.

## Run it (npm scripts wrap the Python commands; Python 3.10+ and Node are all that is needed)
```
npm test                    # unit tests: matched-pairs core, time-scale lag bands (about 20 s)
npm run reproduce:quick     # pipeline check, about 1 minute on CPU (not the reported numbers)
npm run reproduce           # reruns the 2x2, the K sweep and the speed test on CPU and prints them next to reference/ (about 1 hour)
```
Without Node: `python -m pytest -q tests/test_matched_pairs_core.py tests/test_lagband.py`, `python reproduce.py --quick`, `python reproduce.py [--only 2x2 sweep speed]`.

## The other experiments (need trained encoders and/or data; run each script with `--help`)
```
python src/train_clip_encoder.py --kind lejepa --steps 20000            # trains a clip encoder into checkpoints/
python src/lagband.py --encoder checkpoints/<ckpt>.pt                   # lag-band read-out
python src/head_to_head.py --ckpts checkpoints/<ckpt>.pt                # moving-disc comparison table
python src/counted_rank_clips.py --ckpts checkpoints/<ckpt>.pt          # counted vs supplied widths
python src/pixel_estimated_pairs.py --encoders <ckpt-stem>                         # pairs estimated from pixels
python src/run_discrete.py --data shapes3d --cache <dir> --out <dir> --encoders ae vae lejepa dino --seeds 0 1 2
python src/run_discrete.py --data pickcube --cache <dir> --out <dir> --encoders ae vae lejepa dino --seeds 0 1 2
python src/summarize.py <dir>                                           # tables from the discrete runs
python src/benchmark_3dident.py --root <3dident/test> --encoder dino_s
```
## Status of each part (checked on a CPU machine)
- Run end to end at small settings and giving the expected pattern: 2x2, K sweep, speed test, lag-band read-out, counted widths, head-to-head, pixel-estimated pairs, encoder training, discrete runner (synthetic data), unit tests, 3DIdent synthetic sanity test.
- Not run here: Shapes3D, PickCube and 3DIdent on the real data, DINOv2/V-JEPA embeddings, and the full-size reruns (GPU advised for encoder training). The original checkpoints are not included, so retrained encoders will differ slightly.

Data are not included: Shapes3D and PickCube arrays go in `--cache`; 3DIdent is read from `--root`.

## Notes
- Scores: latent MCC; fraction of the ceiling (block R^2 over the whole-embedding R^2, variables with ceiling < 0.10 left out); leakage (best R^2 of a block on another variable).
- Results in the report are single-seed where the report says so (V-JEPA 2.1, pixel-estimated pairs). Scalability is by construction (one pass over second-moment matrices), not load-tested.
- `regression_baseline.py` and `perturbation_baseline.py` are comparison arms, not part of the two methods.
