"""GPU PBC XC gradient of a reference plus relaxed density for ppRPA Gamma-point gradients.

Uniform grids take the density-contracted pass of ``xc_deriv_gpu``; atom-centred Becke grids
a central density derivative of gpu4pyscf's full-response XC gradient.
"""
import numpy as np
import cupy as cp

from lib_pprpa.grad.xc_deriv_gpu import xc_deriv_contracted


def relaxed_xc_gradient(mf, xc_code, dmvo, dm0=None, kpts=None,
                        density_epsilon=None):
    """Nuclear XC gradient for a reference plus relaxed density.

    For a reference AO density ``D`` and relaxed density ``P``, the required
    ppRPA XC term is the nuclear derivative of

    ``E_xc[D] + dE_xc[D]/dD[P]``.

    Uniform grids use the density-contracted ``xc_deriv_contracted``.  For
    atom-centered periodic Becke grids, the derivative of the complete
    ground-state XC gradient is taken along ``P``.  This retains both Becke
    weight and grid-coordinate response without a numerical nuclear gradient.
    The one-dimensional density derivative is central and can be converged
    independently through ``density_epsilon``.
    """
    from gpu4pyscf.pbc.dft import BeckeGrids
    from gpu4pyscf.pbc.grad import krks as pbc_krks_grad

    from lib_pprpa.grad.pbc_xc_response import get_vxc_full_response_multi

    ni = mf._numint
    cell = mf.mol
    grids = mf.grids
    if grids.coords is None:
        grids.build()
    if kpts is None:
        kpts = np.asarray(mf.kpts).reshape(-1, 3)
    else:
        kpts = np.asarray(kpts).reshape(-1, 3)
    if len(kpts) != 1:
        raise NotImplementedError(
            "relaxed_xc_gradient currently supports Gamma-point densities only"
        )
    if dm0 is None:
        dm0 = mf.make_rdm1()
    dm0 = cp.asarray(dm0)
    if dm0.ndim == 2:
        dm0 = dm0[None]
    dmvo = cp.asarray(dmvo)
    if dm0.ndim != 3 or dm0.shape[0] != 1 or dmvo.ndim != 2:
        raise ValueError("expected one reference k-point density and one AO response")
    dmvo = (dmvo + dmvo.T.conj()) * 0.5

    if isinstance(grids, BeckeGrids):
        if density_epsilon is None:
            density_epsilon = getattr(
                mf, "pprpa_xc_density_epsilon", 1e-3)
        density_epsilon = float(density_epsilon)
        if not np.isfinite(density_epsilon) or density_epsilon <= 0:
            raise ValueError("density_epsilon must be finite and positive")
        p = dmvo[None]

        def full_gradient(dm):
            value = pbc_krks_grad.get_vxc_full_response(
                ni, cell, grids, xc_code, dm, kpts, hermi=1)
            return cp.asnumpy(value) if isinstance(value, cp.ndarray) else np.asarray(value)

        # One grid pass for all three densities instead of three passes each
        # re-evaluating the same AOs and Becke weights.  The batched routine is
        # vendored in pbc_xc_response because it is not part of any released
        # gpu4pyscf; see that module for how it differs from the upstream
        # single-density krks.get_vxc_full_response it is adapted from.
        g0, gp, gm = (np.asarray(g) for g in
                      get_vxc_full_response_multi(
                          ni, cell, grids, xc_code,
                          [dm0, dm0 + density_epsilon * p, dm0 - density_epsilon * p],
                          kpts, hermi=1))
        return g0 + (gp - gm) / (2 * density_epsilon)

    if xc_code != mf.xc:
        raise ValueError(f"xc_code {xc_code!r} is not the functional of mf ({mf.xc!r})")
    return cp.asnumpy(xc_deriv_contracted(mf, dm0[0], dmvo))
