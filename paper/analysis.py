"""Reusable analysis functions behind the paper's figures and Table 2 --
imported by paper/figures.ipynb rather than redefined inline, so they can
be read, tested, and reused on their own.

    - fit_kappa: per-architecture convergence-rate regression (kappa)
    - partial_spearman: Spearman correlation controlling for a third variable
    - last_n_steps_mean: a less noisy final-cost estimate than the raw last batch
    - load_results: combine one or more results/ directories into two DataFrames
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr, rankdata

import generic_ansatz
import tracking


def fit_kappa(fp_df: pd.DataFrame) -> pd.DataFrame:
    """Per-circuit convergence rate: fit log(delta) ~= intercept - kappa * n_params
    across every (n_params, delta) point for that circuit_num (from a
    frame_potential.csv-shaped DataFrame).

    `delta` (not `frame_potential` directly) is the right regression target:
    it goes to 0 as an architecture approaches a 2-design, so an idealized
    exponential approach to Haar (`delta ~ A * exp(-kappa * n_params)`) is
    exactly a straight line in log-delta space -- `frame_potential` itself
    plateaus toward the (nonzero) Haar value, so it has no such clean
    log-linear form. `kappa` is the *negative* of the fitted slope, so a
    bigger kappa means faster convergence per parameter.

    Needs at least 2 distinct n_params values per circuit to regress at all
    (silently excluded otherwise); exactly 2 points gives a trivial,
    meaningless r_squared = 1 (a line always fits two points) -- check
    n_points before trusting a row's r_squared.

    Returns one row per regressed circuit_num: k, r_squared, intercept,
    p_value, n_points, architecture (the (connectivity, structure) group,
    see generic_ansatz.get_architecture_from_code), rotation (the rotation
    digit), x_min/x_max (the n_params range the fit was built on -- needed
    to tell a real estimate, inside this range, from an extrapolation).
    """
    rows = []
    for circuit_num, group in fp_df.groupby("circuit_num"):
        group = group.dropna(subset=["n_params", "delta"])
        group = group[group["delta"] > 0]  # log(delta) undefined/meaningless at or below 0
        x = group["n_params"].to_numpy(dtype=float)
        y = np.log(group["delta"].to_numpy(dtype=float))
        if len(np.unique(x)) < 2:
            continue
        res = linregress(x, y)
        rows.append({
            "circuit_num": circuit_num,
            "k": -res.slope,
            "r_squared": res.rvalue ** 2,
            "intercept": res.intercept,
            "p_value": res.pvalue,
            "n_points": len(x),
            "architecture": generic_ansatz.get_architecture_from_code(circuit_num),
            "rotation": circuit_num // 10000,
            "x_min": x.min(),
            "x_max": x.max(),
        })
    return pd.DataFrame(rows)


def partial_spearman(x, y, z):
    """Spearman partial correlation between x and y, controlling for z:
    rank all three, linearly regress z's ranks out of x's and y's ranks,
    then Pearson-correlate the residuals (equivalent to a partial Spearman).

    Returns (rho, p_value), same shape as scipy.stats.spearmanr's output.
    """
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)

    def residualize(a, b):
        slope, intercept = np.polyfit(b, a, 1)
        return a - (slope * b + intercept)

    return pearsonr(residualize(rx, rz), residualize(ry, rz))


def last_n_steps_mean(df_exp: pd.DataFrame, df_costs: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Add a `final_cost_avgN` column to df_exp: the mean of each run's last
    `n` cost-curve steps, instead of trusting the single last (noisy) batch
    loss that `final_cost` already holds.

    `df_costs` must have `experiment_id` and `costs` columns (as returned by
    load_results below). Returns a copy of df_exp with the new column;
    rows whose id has no matching cost curve get NaN there.
    """
    cost_lookup = df_costs.set_index("experiment_id")["costs"].apply(lambda c: np.mean(c[-n:]))
    df_exp = df_exp.copy()
    df_exp[f"final_cost_avg{n}"] = df_exp["id"].map(cost_lookup)
    return df_exp


def load_results(sources: list[tuple[str, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine one or more results/ directories into (df_exp, df_costs).

    sources: list of (path, label) pairs, e.g. [("../paper/data", "paper")].
    Each directory's rows get a `source` column set to its label, so
    multiple directories (e.g. a local run and a published dataset) can be
    told apart after concatenation. A path that doesn't exist is skipped
    with a printed note rather than raising.
    """
    exp_frames, cost_frames = [], []
    for path, label in sources:
        if not os.path.isdir(path):
            print(f"skipping '{label}': {path} does not exist (nothing there yet)")
            continue
        df_exp = pd.DataFrame(tracking.load_experiments(path=path))
        df_exp["source"] = label
        df_costs = pd.DataFrame(tracking.load_costs(path=path))
        df_costs["source"] = label
        print(f"{label}: {len(df_exp)} experiments, {len(df_costs)} cost curves ({path})")
        if len(df_exp):
            exp_frames.append(df_exp)
            cost_frames.append(df_costs)
    df_exp = pd.concat(exp_frames, ignore_index=True) if exp_frames else pd.DataFrame()
    df_costs = pd.concat(cost_frames, ignore_index=True) if cost_frames else pd.DataFrame()
    return df_exp, df_costs
