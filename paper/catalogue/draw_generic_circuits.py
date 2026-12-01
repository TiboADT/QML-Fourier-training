"""Draw every generic_ansatz architecture (generic_ansatz.list_architectures(),
93 distinct codes) into one multi-page PDF for the paper's circuit
catalogue -- one page per circuit, parameter values omitted (see
checks/show.py's --decimals, same default here). Run from the repo root:

    python paper/catalogue/draw_generic_circuits.py
    python paper/catalogue/draw_generic_circuits.py --n-qubits 4 --reps 2 --out paper/catalogue/generic_circuits.pdf
"""

import argparse
import os
import sys

import torch
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import pennylane as qp

# repo root (two levels up from paper/catalogue/), so generic_ansatz/
# architectures import the same way check.py's own dispatcher would --
# lets this run directly instead of needing python -m from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import generic_ansatz
from architectures import get_architecture
from checks.show import _build_tape


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-qubits", type=int, default=4)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--out", default="paper/catalogue/generic_circuits.pdf")
    args = p.parse_args(argv)

    codes = generic_ansatz.list_architectures()
    print(f"{len(codes)} architectures -- n_qubits={args.n_qubits}, reps={args.reps} -> {args.out}")

    with PdfPages(args.out) as pdf:
        for code in codes:
            spec = generic_ansatz.decode(code)
            arch = get_architecture(code, generic=True)
            shape = arch.weight_shape(args.n_qubits, args.reps)
            weights = 2 * torch.pi * torch.rand(shape, dtype=torch.float64)
            tape = _build_tape(
                lambda: arch.build(weights, wires=list(range(args.n_qubits)))
            )
            fig, ax = qp.drawer.tape_mpl(tape, decimals=None)
            ax.set_title(f"{code}  (rotation={spec.rotation}, "
                         f"connectivity={spec.connectivity}/{spec.structure}, "
                         f"gate={spec.gate_class}/{spec.gate})", fontsize=10)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
