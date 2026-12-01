# Haar-Inspired Ansatz Design for Quantum Neural Networks

Code for *"Toward Haar-Inspired Ansatz Design for Quantum Neural
Networks"* (Ardant, Vialle, Rontani — paper link to be added once
published; see [`CITATION.cff`](CITATION.cff)).

We classify layered variational circuits ("ansätze") by a 5-digit code —
rotation layer, connectivity, entangling structure, two-qubit gate — and
measure how close each one gets to a Haar-random unitary 2-design via its
**frame potential** `F^(2)`. We then train the same architectures on
synthetic Fourier-regression tasks and ask whether the frame-potential gap
predicts trainability better than parameter count alone.

This repository has two parts:

- **The paper's code and data** — `circuits.py`, `generic_ansatz.py`,
  `frame_potential.py`, `training.py`, `run.py`, and `paper/` (figures,
  analysis, the published dataset). This is what the sections below cover.
- **`extras/`** — related code not used in the paper (range-limited
  connectivity, two of the three calibration checks, timing benchmarks).
  Kept for anyone exploring further; see [`extras/`](extras/) if curious,
  otherwise ignore it.

## Install

Requires Python 3.10+. No GPU/CUDA needed — circuits run on PennyLane's
`default.qubit` simulator, backed by PyTorch. `run.py frame-potential`
takes a `--device cuda` flag to run the unitary-construction/estimation
math on a GPU if one is available (it moves PyTorch tensors there; no
separate PennyLane plugin is required); `run.py train`'s models are small
enough that it always runs on CPU.

```bash
make install
source .venv/bin/activate
```

Then, to see the three main pieces (a circuit, its frame potential, and
training it) in under a minute, open
[`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) — self-contained,
no pre-existing data needed.

## Reproduce the paper

```bash
python run.py frame-potential --generic --n-qubits 6 --max-params 200 --t 2 --converge --seed 0 --out paper/data/
python run.py train --generic --n-qubits 6 --layers 3 --max-params 600 --max-steps 200 --seed 0 --out paper/data/
```

Both sweep every one of `generic_ansatz`'s 93 digit-distinct codes by
default (no `--circuits` given); the paper reports **87** architectures
because 6 of those 93 build the exact same circuit as another one on the
list under certain gate choices (`generic_ansatz.EQUIVALENT` and
`NO_ENTANGLEMENT` — see that module's docstring) and are deduplicated in
the analysis, not in the sweep.

**Caveat:** the exact `--seed` used for the runs behind the published
figures was not recorded at the time (an open item from the
pre-publication review — see
[`paper/data/README.md`](paper/data/README.md) for the full provenance
trail of the published `frame_potential.csv`/`experiments.csv`). The
commands above reproduce the same sweep shape; they are not guaranteed
bit-identical to the original run.

Once you have data (your own, or the [published one](paper/data/README.md)),
open [`paper/figures.ipynb`](paper/figures.ipynb) to reproduce Figures 2,
3, 5 and Table 2. The reusable analysis behind it (the convergence-rate
fit, the partial-correlation test, the cost-averaging helper) lives in
[`paper/analysis.py`](paper/analysis.py), not redefined inline.

## The ansatz code

Every architecture is a 5-digit code `[rotation][connectivity][structure][gate_class][gate]`:

| Digit | Meaning | Values |
|---|---|---|
| rotation | angles per wire per rotation layer | `1`=RY, `2`=RX+RZ, `3`=full `Rot` |
| connectivity | which wires an entangling layer may touch | `0`=none, `1`=local, `2`=all-to-all |
| structure (if local) | how the entangling pairs are chosen | `0`=sequential, `1`=brickwork, `2`=double brickwork, `3`=circular alternating, `4`=circular, single wrap |
| gate_class | entangler type | `0`=none, `1`=fixed, `2`=parametrized |
| gate (if gate_class ≠ 0) | which gate | fixed: `0`=CNOT, `1`=CZ — parametrized: `0`=CRX, `1`=CRY, `2`=CRZ |

e.g. `21110` = RX+RZ rotation, local connectivity, brickwork structure, fixed CNOT. See `generic_ansatz.py`'s module docstring for the full
specification, and `circuits.py` for the 19 fixed, hand-written
architectures of Sim et al. that this generalises (`circuit_set(1-19)`,
plus a few extras used only in ablations: `30`, `32`, `33`, `34`).

Draw any circuit (text in the terminal, or `--mpl` for a figure):

```bash
python check.py show 21110 --generic --n-qubits 4 --reps 2
python check.py show 7 --n-qubits 6 --reps 2 --mpl
```

The full catalogue of all 93 architectures (`paper/catalogue/`) is what
Appendix C's figure is built from — see that folder's docstrings for how
to rebuild it.

## Code map

| File | What it does |
|---|---|
| `circuits.py` | The 19 hand-written architectures of Sim et al., plus a few ablation extras (`circuit_set`). |
| `generic_ansatz.py` | The 5-digit encoding above (`decode`, `build`, `list_architectures`). |
| `architectures.py` | `Architecture(num, generic)` — one object wrapping either `circuit_set` or `generic_ansatz`, so the rest of the code never branches on `generic` by hand. |
| `simulation.py` | Batched, GPU-friendly unitary construction from a circuit's gate sequence. |
| `frame_potential.py` | The `Estimate` accumulator and the Monte Carlo estimators built on it (`estimate_once`, `estimate_until_converged`). |
| `haar_reparam.py` | The exact-Haar reparametrization behind circuit 34's two-qubit block. |
| `results_io.py` | Shared, safe CSV-append logic (refuses to append under a mismatched header) used by both CSV writers below. |
| `training.py` | The Fourier-regression targets, the re-uploading QNode, and the training loop. |
| `tracking.py` | Runs a training job and records it to `experiments.csv` + one `.npy` cost curve per run. |
| `run.py` | The CLI: `run.py train` and `run.py frame-potential`. `--help` on either for the full flag list. |
| `check.py` / `checks/` | A second CLI for one-off validation/inspection (`show`, `validate`, `benchmark`), as opposed to `run.py`'s logged sweeps. |
| `paper/` | Everything specific to reproducing the paper's figures and data — see above. |
| `notebooks/quickstart.ipynb` | The fast, self-contained tour linked above. |

## Output files

`run.py frame-potential --out <dir>/` appends to `<dir>/frame_potential.csv`:

| Column | Meaning |
|---|---|
| `id`, `timestamp`, `git_commit`, `seed` | provenance |
| `circuit_num`, `generic`, `n_qubits`, `reps` | which architecture, how many qubits/repetitions |
| `t` | the frame-potential order (`F^(t)`) |
| `n_params` | trainable parameters this architecture actually reads at this depth |
| `frame_potential`, `haar_value`, `delta`, `ratio` | the estimate, the exact Haar value (`t!`), and their difference/ratio |
| `variance`, `fidelity_error`, `variance_inflation` | the estimate's 95% CI and how much pair-correlation widened it versus a naive estimate |
| `n_pairs`, `device`, `dtype` | how many unitary pairs were sampled, and where/at what precision |

`run.py train --out <dir>/` appends to `<dir>/experiments.csv` (metadata)
and saves each run's full cost curve to `<dir>/costs/<id>.npy`:

| Column | Meaning |
|---|---|
| `id`, `timestamp`, `git_commit`, `seed` | provenance |
| `circuit_num`, `generic`, `n_qubits`, `layers`, `ansatz_reps` | which architecture, how it's stacked |
| `n_params` | trainable parameters, `layers` already multiplied in |
| `n_train_samples`, `max_steps`, `batch_size`, `n_expvals` | training setup, and how many circuit evaluations it actually cost |
| `initial_cost`, `final_cost` | the first and last optimizer step's batch loss (noisy — `paper/analysis.last_n_steps_mean` averages the tail instead) |

## Validation

Before trusting a frame-potential number, `check.py validate` confirms
the estimator itself against ensembles with a known answer — most
importantly the Clifford group, an *exact* 3-design, so `F^(t)` must come
out to exactly `t!`:

```bash
python check.py validate --only clifford
```

```
--- exact, n_qubits=2 (|Cl(2)| = 11,520, d=4) ---
  enumerated 11520 unitaries in 0.5s
  t=1  F=0.999999972617  Haar=1  |delta|=2.74e-08  [OK]
  t=2  F=1.999999890469  Haar=2  |delta|=1.10e-07  [OK]
  t=3  F=5.999999507109  Haar=6  |delta|=4.93e-07  [OK]
```

`[OK]` means the exact (zero-variance) check matched to float precision;
run `python check.py validate` with no `--only` for every check
(Clifford, the local-random KAK1 block, and the connectivity-range
comparison).

## Citing this work

```bibtex
@software{ardant_haar_ansatz,
  title  = {Toward Haar-Inspired Ansatz Design for Quantum Neural Networks},
  author = {Ardant, Thibaud and Vialle, Stéphane and Rontani, Damien},
  url    = {https://github.com/TiboADT/QML-Fourier-training}
}
```

Or see [`CITATION.cff`](CITATION.cff) (GitHub renders a "Cite this
repository" button from it automatically).

## License and AI use

Apache License 2.0 — see [`LICENSE`](LICENSE).

Parts of this codebase (refactoring, tests, documentation, this README)
were written with AI coding assistance (Claude Code); all scientific
claims, the modeling choices, and the paper's content are the authors'
own.
