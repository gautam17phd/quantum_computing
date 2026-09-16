#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 30 11:28:10 2026

@author: lomdi_pro
"""

"""
Mirror-perturbation test: does the descriptor distinguish a realistic,
multi-atom perturbed geometry from its exact mirror image (every atom's
displacement from equilibrium negated simultaneously)?

This directly tests whether the exact "cannot tell stretch from
compression" degeneracy found in the single-bond-only sweep (see
find_symmetry_mechanism.py -- confirmed there to hold ONLY when every
other atom sits at EXACT equilibrium, and to break down immediately once
a bystander atom has any nonzero deviation) survives in a REALISTIC,
multi-coordinate perturbation regime. Real molecular structures perturb
many internal coordinates simultaneously (thermal motion, a reaction
coordinate), not one bond in isolation, so this is the relevant test for
whether the earlier finding matters in practice.

Unlike rattle(), which uses independent random draws for different
samples, this generates ONE random displacement field per pair and uses
it both as-is and exactly negated, so any descriptor difference is
attributable ONLY to the global sign flip -- not to comparing two
unrelated random perturbations.

Requires: qiskit, ase, matplotlib, numpy, networkx.
molecular_qmi_qiskit.py and ase_bridge.py must be importable (same folder).
"""

import numpy as np
import matplotlib.pyplot as plt
from ase import Atoms

from ase_bridge import ase_to_molecule
from molecular_qmi_qiskit import encode_molecule


def build_ucl5_equilibrium(r_eq_val: float = 2.5) -> Atoms:
    """Square-pyramidal-like UCl5: ligands at +x,-x,+y,-y,+z (no -z)."""
    directions = np.array([
        [1, 0, 0], [-1, 0, 0],
        [0, 1, 0], [0, -1, 0],
        [0, 0, 1],
    ], dtype=float)
    positions = [np.zeros(3)] + [d * r_eq_val for d in directions]
    return Atoms(symbols=['U'] + ['Cl'] * 5, positions=positions)


def build_mirror_pair(rng: np.random.Generator, equilibrium_atoms: Atoms, magnitude: float = 0.05):
    """
    Returns (plus_atoms, minus_atoms): equilibrium_atoms perturbed by one
    random displacement field, and by its EXACT negation. Every atom
    (including the center) gets an independent 3D Gaussian displacement --
    generated explicitly (not via rattle()) so it can be negated exactly.
    """
    n_atoms = len(equilibrium_atoms)
    displacement = magnitude * rng.standard_normal((n_atoms, 3))
    eq_pos = equilibrium_atoms.get_positions()

    plus_atoms = equilibrium_atoms.copy()
    plus_atoms.set_positions(eq_pos + displacement)

    minus_atoms = equilibrium_atoms.copy()
    minus_atoms.set_positions(eq_pos - displacement)

    return plus_atoms, minus_atoms


def run_mirror_test(L_values, n_pairs: int = 30, magnitude: float = 0.05,
                     r_eq_val: float = 2.5, cutoff_scale: float = 1.5, seed0: int = 0):
    """
    Returns (results, n_bonds). results[L] holds:
        mean_l2_diff, std_l2_diff, max_l2_diff : stats of ||desc(+) - desc(-)||
                                                  across the n_pairs mirror pairs
        typical_scale : per-eigenvalue std of the plus-sample descriptors
                         across pairs, for scale comparison (how big is a
                         "typical" descriptor difference between UNRELATED
                         perturbed geometries, for context)
    """
    equilibrium_atoms = build_ucl5_equilibrium(r_eq_val)
    equilibrium_mol = ase_to_molecule(equilibrium_atoms, cutoff_scale=cutoff_scale)
    fixed_r_eq = equilibrium_mol.r_eq
    n_bonds = equilibrium_mol.n_bonds()
    print(f"Equilibrium bonds detected: {equilibrium_mol.bonds}  (n_bonds={n_bonds})")

    # pre-generate all mirror pairs once, reused across every L
    pairs = []
    for p in range(n_pairs):
        rng = np.random.default_rng(seed0 + p)
        plus_atoms, minus_atoms = build_mirror_pair(rng, equilibrium_atoms, magnitude)
        pairs.append((plus_atoms, minus_atoms))

    results = {}
    for L in L_values:
        diffs = np.zeros((n_pairs, n_bonds))
        plus_descs = np.zeros((n_pairs, n_bonds))
        for p, (plus_atoms, minus_atoms) in enumerate(pairs):
            plus_mol = ase_to_molecule(plus_atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)
            minus_mol = ase_to_molecule(minus_atoms, cutoff_scale=cutoff_scale, r_eq=fixed_r_eq)
            _, _, desc_plus = encode_molecule(plus_mol, layers=L)
            _, _, desc_minus = encode_molecule(minus_mol, layers=L)
            plus_descs[p] = desc_plus
            diffs[p] = desc_plus - desc_minus

        l2_diff = np.linalg.norm(diffs, axis=1)  # per-pair L2 distance
        typical_scale = np.std(plus_descs, axis=0)  # spread across UNRELATED pairs, for context

        results[L] = {
            "mean_l2_diff": float(l2_diff.mean()),
            "std_l2_diff": float(l2_diff.std()),
            "max_l2_diff": float(l2_diff.max()),
            "typical_scale": typical_scale,
        }
        print(f"L={L}: mean ||desc(+) - desc(-)|| = {results[L]['mean_l2_diff']:.4f} "
              f"(± {results[L]['std_l2_diff']:.4f}, max {results[L]['max_l2_diff']:.4f})  "
              f"| typical spread across unrelated pairs ~ {np.linalg.norm(typical_scale):.4f}")

    return results, n_bonds


def plot_mirror_test(results, savepath=None):
    L_values = sorted(results.keys())
    means = [results[L]["mean_l2_diff"] for L in L_values]
    stds = [results[L]["std_l2_diff"] for L in L_values]
    scales = [float(np.linalg.norm(results[L]["typical_scale"])) for L in L_values]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(L_values, means, yerr=stds, marker='o', capsize=3,
                label="||descriptor(+) − descriptor(−)||  (mirror pairs)")
    ax.plot(L_values, scales, marker='s', linestyle='--',
            label="typical spread across UNRELATED perturbed samples")
    ax.set_xlabel("Circuit depth L")
    ax.set_ylabel("L2 distance between descriptors")
    ax.set_title("Mirror-perturbation test: sign-sensitivity under realistic multi-atom noise")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=150)
        print(f"Saved {savepath}")
    return fig


if __name__ == "__main__":
    L_values = list(range(1, 13))
    results, n_bonds = run_mirror_test(L_values, n_pairs=30, magnitude=0.05)
    fig = plot_mirror_test(results, savepath="mirror_test.png")
    plt.show()