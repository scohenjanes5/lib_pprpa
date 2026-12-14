"""Becke-grid XC nuclear gradient of the pp-RPA relaxed density (periodic, Gamma point).

``relaxed_xc_gradient_becke`` differentiates gpu4pyscf's full-response XC gradient (Becke weight
and grid-coordinate response included) along the relaxed density by a central difference; its
three densities take one grid pass of ``get_vxc_full_response_multi``, adapted from
``gpu4pyscf.pbc.grad.krks.get_vxc_full_response`` (Apache License 2.0): a sequence of densities,
the weight term accumulated in the ``ao_deriv + 1`` pass, one ``eval_xc_eff(deriv=1)`` call,
the weight derivative shared by all densities and the GGA/MGGA branches merged.  The per-point
arithmetic and the block order are upstream's.
"""

# Copyright 2025 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import cupy as cp
from gpu4pyscf.pbc.dft import BeckeGrids
from gpu4pyscf.pbc.dft.gen_grid import get_becke_weight_derivative
from gpu4pyscf.pbc.grad import krhf as krhf_grad
from gpu4pyscf.pbc.grad.krks import _d1_dot_, _gga_grad_sum_, _tau_grad_dot_

__all__ = ['get_vxc_full_response_multi', 'relaxed_xc_gradient_becke']


def get_vxc_full_response_multi(ni, cell, grids, xc_code, dms, kpts, hermi=1):
    '''dExc/dR (with Becke grid response) for several densities in one grid pass.

    dms : sequence of (nkpts, nao, nao) arrays.  Returns a list of
    (natm, 3) numpy arrays in the same order, each equal to
    gpu4pyscf.pbc.grad.krks.get_vxc_full_response(ni, cell, grids, xc_code,
    dm, kpts, hermi).
    '''
    assert isinstance(grids, BeckeGrids)
    assert hermi == 1, "Only hermitian dm_kpts is supported"
    dms = [cp.asarray(dm) for dm in dms]
    for dm in dms:
        assert dm.ndim == 3
    ndm = len(dms)
    xctype = ni._xc_type(xc_code)
    nao, natm, nkpts = cell.nao, cell.natm, len(kpts)
    ngrids = grids.coords.shape[0]
    if xctype in ('LDA',):
        ao_deriv = 0
    elif xctype in ('GGA', 'MGGA'):
        ao_deriv = 1
    else:
        raise NotImplementedError(f"Unrecognized xctype = {xctype}")

    de_w = [cp.zeros((natm, 3), dtype=cp.float64) for _ in range(ndm)]
    de_rho = [cp.zeros((natm, 3), dtype=dm.dtype) for dm in dms]
    dvmat = [cp.zeros((nkpts, 3, nao, nao), dtype=dm.dtype) for dm in dms]

    g1 = 0
    # one pass at ao_deriv+1: ao_ks[:, :4] is what upstream's separate first pass used
    for ao_ks, weight, coords in ni.block_loop(cell, grids, ao_deriv + 1, kpts):
        g0, g1 = g1, g1 + weight.size
        i_atom = int(grids.supatm_to_atm_idx[grids.supatm_idx[g0]])
        assert cp.max(cp.abs(grids.supatm_to_atm_idx[grids.supatm_idx[g0:g1]] - i_atom)) == 0
        # density-independent: once per block for every dm
        dweight_dA = get_becke_weight_derivative(grids, natm, (g0, g1))

        for n, dm in enumerate(dms):
            if xctype == 'LDA':
                rho = ni.eval_rho(cell, ao_ks[:, 0], dm, xctype=xctype, hermi=hermi)
                # one deriv=1 call returns exc and vxc together
                exc, vxc = ni.eval_xc_eff(xc_code, rho, deriv=1, xctype=xctype, spin=0)[:2]
                rho0 = rho if rho.ndim == 1 else rho[0]
                de_w[n] += cp.einsum("Adg->Ad", dweight_dA * (rho0 * exc))
                wv = weight * vxc[0]
                aow = cp.einsum('kpi,p->kpi', ao_ks[:, 0], wv)
                for kn in range(nkpts):
                    vtmp = _d1_dot_(ao_ks[kn, 1:4], aow[kn])
                    dvmat[n][kn] += vtmp
                    de_rho[n][i_atom] += cp.einsum('xij,ji->x', vtmp, dm[kn]) * 2
            else:  # upstream's GGA and MGGA branches merged
                rho = ni.eval_rho(cell, ao_ks[:, :4], dm, xctype=xctype, hermi=hermi)
                exc, vxc = ni.eval_xc_eff(xc_code, rho, deriv=1, xctype=xctype, spin=0)[:2]
                rho0 = rho[0]
                de_w[n] += cp.einsum("Adg->Ad", dweight_dA * (rho0 * exc))
                wv = weight * vxc
                wv[0] *= .5
                if xctype == 'MGGA':
                    wv[4] *= .5  # for the factor 1/2 in tau
                for kn in range(nkpts):
                    vtmp = _gga_grad_sum_(ao_ks[kn], wv[:4])
                    if xctype == 'MGGA':
                        vtmp = vtmp + _tau_grad_dot_(ao_ks[kn], wv[4])
                    dvmat[n][kn] += vtmp
                    de_rho[n][i_atom] += cp.einsum('xij,ji->x', vtmp, dm[kn]) * 2
        dweight_dA = None
    assert g1 == ngrids

    out = []
    for n, dm in enumerate(dms):
        exc = de_rho[n].get().real
        exc -= krhf_grad.contract_h1e_dm(cell, dvmat[n], dm, hermi=1)
        exc *= 1.0 / nkpts
        exc += de_w[n].get()
        out.append(exc)
    return out


def relaxed_xc_gradient_becke(mf, dm0, dm1, density_epsilon):
    '''(natm, 3) NumPy: the nuclear derivative of E_xc[dm0] + dE_xc/dD[dm1] on mf's Becke grids,
    grid response included, the dm1 derivative a central difference of step density_epsilon.

    mf : gpu4pyscf Gamma-point KRKS on ``BeckeGrids``.
    dm0 : (nao, nao) reference density; dm1 : (nao, nao) relaxed density, symmetrised here.
    '''
    grids = mf.grids
    if not isinstance(grids, BeckeGrids):
        raise TypeError('relaxed_xc_gradient_becke needs BeckeGrids')
    kpts = np.asarray(mf.kpts).reshape(-1, 3)
    if len(kpts) != 1 or abs(kpts).max() > 0:
        raise NotImplementedError('relaxed_xc_gradient_becke is Gamma-point only')
    density_epsilon = float(density_epsilon)
    if not np.isfinite(density_epsilon) or density_epsilon <= 0:
        raise ValueError('density_epsilon must be finite and positive')
    if grids.coords is None:
        grids.build()
    dm0 = cp.asarray(dm0)
    dm1 = cp.asarray(dm1)
    if dm0.shape != dm1.shape or dm0.ndim != 2:
        raise ValueError('expected one (nao, nao) reference density and one AO response')
    dm0 = dm0[None]
    p = ((dm1 + dm1.T.conj()) * 0.5)[None] * density_epsilon
    g0, gp, gm = get_vxc_full_response_multi(
        mf._numint, mf.cell, grids, mf.xc, [dm0, dm0 + p, dm0 - p], kpts, hermi=1)
    return g0 + (gp - gm) / (2 * density_epsilon)
