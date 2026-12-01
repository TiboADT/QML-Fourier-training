# paper/data/ — gitignored

This directory is the dataset `paper/figures.ipynb` and `paper/analysis.py`
read from. The files themselves are **not** tracked in git (see
`.gitignore`) — only this README is. Publish the actual files separately
(Recherche Data Gouv / Zenodo, see the main README) and link the DOI here
and in `paper/figures.ipynb`.

## `frame_potential.csv`

1,238 rows, filtered from `results/remote/frame_potential.csv` to exactly
`git_commit == a60811981e5b01e2f3bfd4443c59ad43059204b7` (the `a608119`
commit the paper's Appendix B cites). The unfiltered file also contains
919 later rows (commit `da77a40` onward) from follow-up sweeps that are
**not** part of the published results — those were deliberately excluded
here.

## `experiments.csv` + `costs/*.npy`

6,717 rows, copied from `results/remote/experiments.csv` with one fix: a
single corrupted line (two rows glued together with no newline between
them — a known pre-existing bug) was split back into two. No rows were
added, removed, or filtered otherwise. `costs/` holds exactly the
6,717 cost-curve files these rows reference (the source directory has 448
extra, unreferenced files from other runs — not copied here).

**Known discrepancy, not yet resolved — this is the one open item from
the pre-publication code review ("the paper's training command does not
reproduce its own run"):** `appendix_methods.tex` states this file was
produced at commit `a608119`, but it has no `git_commit` column to verify
that against, and its timestamps (2026-10-28T16:11 through
2026-10-29T18:38) run entirely *after* `a608119` was committed
(2026-10-28T11:51) and span three later commits — `da77a40`, `78388e4`,
`1a6028b` — all about multiprocessing/worker reliability per their commit
messages, not training math. The actual numbers in this file have not
been shown to change because of that; the methods text's claimed commit
is simply unverifiable as written. Before citing this file in the final
paper, either re-run the training sweep at `a608119` to get a verifiable
match, or correct `appendix_methods.tex`'s wording (currently: "commit
a608119, 6 qubits, t = 2").

## Regenerating from scratch

```bash
python run.py frame-potential --circuits 1-19 30 32-34 --generic --n-qubits 6 --reps 1 2 3 --t 2 --seed 0 --out paper/data/
python run.py train --circuits 1-19 30 32-34 --generic --n-qubits 6 --layers 3 --seed 0 --out paper/data/
```

(illustrative — match the actual sweep parameters used for the final
submission; see `README.md`'s "Reproduce the paper" section).
