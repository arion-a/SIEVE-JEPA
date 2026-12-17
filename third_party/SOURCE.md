# Vendored DSReg code (verbatim, read-only copy)

Source: https://github.com/kunwuz/dsreg (linked from the paper's project page https://dsreg.github.io/ and arXiv:2610.09457).
Files copied as served on 2026-12-06 from branch `main`: `dsreg/{__init__,fit,jacobian,rotation}.py`, `experiments/synthetic/{world,metrics}.py`.
Last commit touching `dsreg/` and `experiments/synthetic/`: 48464d7 (first commit, Oct 6 2026); repo HEAD at read time: 7e82379 ("Add MIT license").
Licence: MIT (repo); `experiments/synthetic/` files adapted from klindtlab/lejepa-identifiability (MIT, David Klindt).
Not copied: `encoder.py`, `lejepa.py`, `run.py` (these train the paper's LeJEPA encoder and need a GPU), the Lean proof.
The copied files were retyped from the served text; no edits were intended. All comparison code lives outside this folder.
