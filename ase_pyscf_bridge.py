"""
Bridge from ASE Atoms objects to PySCF single-point energy calculations,
for use as a REAL electronic-structure regression target in place of the
toy harmonic energy used throughout downstream_task.py / nonlinear_test.py.

IMPORTANT: PySCF is not installed in the sandbox used to write this code
(no network access to install it here), so NONE of this has been executed.
Everything below is written against PySCF's documented API from memory --
validate it yourself on a small, well-behaved molecule (see
real_dft_downstream_test.py's ClF5 example) before trusting it on anything
larger, open-shell, or requiring an ECP.

Requires: pyscf, ase.
"""

import numpy as np
from pyscf import gto, scf, dft


def ase_to_pyscf_mole(atoms, basis='def2-svp', ecp=None, charge=0, spin=0, verbose=0):
    """
    atoms: ASE Atoms object.
    basis: PySCF basis set name (string) or dict {element: basis_name}.
    ecp: None, or a PySCF ECP name (string) or dict {element: ecp_name}.
        REQUIRED for heavy elements (lanthanides/actinides) under basis
        families like def2 that don't provide all-electron treatment for
        them. Leave None for main-group-only molecules (e.g. ClF5).
    charge: net molecular charge.
    spin: 2S, the number of unpaired electrons -- 0 for a closed-shell
        singlet. UCl5 (U(V), formally 5f^1) is expected to need spin=1
        (one unpaired electron, a doublet) -- do not assume spin=0 for it.
    """
    mol = gto.Mole()
    mol.atom = [[sym, tuple(pos)] for sym, pos in
                zip(atoms.get_chemical_symbols(), atoms.get_positions())]
    mol.unit = 'Angstrom'
    mol.basis = basis
    if ecp is not None:
        mol.ecp = ecp
    mol.charge = charge
    mol.spin = spin
    mol.verbose = verbose
    mol.build()
    return mol


def compute_scf_energy(atoms, basis='def2-svp', ecp=None, charge=0, spin=0,
                        method='hf', xc='b3lyp', verbose=0):
    """
    Returns the total SCF energy (Hartree) for the given geometry.
    method: 'hf' for Hartree-Fock, 'dft' for Kohn-Sham (uses `xc`).
    Uses restricted (RHF/RKS) for spin=0, unrestricted (UHF/UKS) otherwise.
    Prints a warning (does not raise) if the SCF did not converge -- check
    for this explicitly rather than assuming every returned energy is
    trustworthy, especially for open-shell / heavy-element systems.
    """
    mol = ase_to_pyscf_mole(atoms, basis=basis, ecp=ecp, charge=charge,
                              spin=spin, verbose=verbose)
    if method == 'hf':
        mf = scf.RHF(mol) if spin == 0 else scf.UHF(mol)
    elif method == 'dft':
        mf = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
        mf.xc = xc
    else:
        raise ValueError(f"Unknown method '{method}', expected 'hf' or 'dft'")

    energy = mf.kernel()
    if not mf.converged:
        print(f"  WARNING: SCF did not converge for this geometry (E={energy})")
    return float(energy)