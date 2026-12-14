'''Pairing-exchange force of the Gamma-point pp-RPA gradient for X = C M C^T, L = C M.

As ``grad.pprpa_gamma`` (vk[x]_il = -sum_jk (d_x i j|k l) X_jk traced with 2 X over i in A):
    de[A, x] = -2 sum_{i in A} sum_m L_im (vol/ngrid) sum_g d_x ao_i(g) W_m(g),
    W_m = sum_n phiL_n W[phiC_n phiC_m]  (bare Coulomb, G=0 dropped, phiL = M^T phiC),
one FFT pass over the r(r+1)/2 codensity pairs (``gpu_exchange.PotentialSum``) and one pass
over the gradient AOs.  Exact for a general M (``hermi=0``: singlet and triplet amplitudes
alike); the sign: ``eval_ao(deriv=1)`` differentiates by the electron coordinate.  W is also the ket grid of K[X] C
(``gpu_coulomb.ao_project``), so one ``pair_potential_lowrank`` serves both.
'''

import numpy as np
import cupy as cp
from pyscf import lib
from pyscf.lib import logger
from gpu4pyscf.pbc import tools as gtools

from lib_pprpa.gpu_coulomb import ao_force, half_kernel, mo_on_grid
from lib_pprpa.gpu_exchange import PotentialSum, pair_terms
from lib_pprpa.gpu_mem import (EXCHANGE_FFT_BYTES, FFT_BATCH_MIN, free_bytes, max_fft_batch,
                               plan_budget)
from lib_pprpa.gpu_multi import default_devices, each, run

__all__ = ['pairing_k_force_lowrank', 'pair_potential_lowrank']


def _potential(cell, mesh, C, M, keep, store_phil, devices, log):
    '''W (len(keep), ngrid) CuPy on devices[0] for the columns ``keep`` of C, over the pairs
    of kept columns: ``gpu_exchange``'s pair pass for D = phiL phiC^T.  The FFT batches of pairs
    are dispatched over ``devices``; each rank accumulates its own W and the partials are added
    on devices[0].'''
    t0 = log.init_timer()
    r = len(keep)
    ngrid = int(np.prod(mesh))
    devices = default_devices(devices)
    nshare = max(devices.count(d) for d in devices)
    Mk = M[:, keep]                                         # (nC, r)
    # pairs (j, i <= j) of kept columns, row-major; codensities index phiC
    jj, ii = np.tril_indices(r)
    npair = len(jj)
    with cp.cuda.Device(devices[0]):
        # planned before setup: each rank on a device holds phiC and its W
        free = free_bytes() - nshare * (C.shape[1] + r) * ngrid * 8
    phil_bytes = nshare * r * ngrid * 8
    if store_phil is None:
        store_phil = phil_bytes + FFT_BATCH_MIN * EXCHANGE_FFT_BYTES * ngrid <= plan_budget(free)
    if store_phil:
        free -= phil_bytes
        fft_bytes = EXCHANGE_FFT_BYTES
    else:
        fft_bytes = EXCHANGE_FFT_BYTES + 16                 # a batch's phiL rows, two per pair
    blk = max(1, min(npair, plan_budget(free) // (fft_bytes * ngrid), max_fft_batch(ngrid)))
    log.debug('pairing potential: rank %d, store_phil %s, %d pairs per FFT batch, %d device(s)',
              r, store_phil, blk, len(devices))

    def setup(rank):
        phiC, = mo_on_grid(cell, [C], mesh)
        Mk_d = cp.asarray(Mk)
        w_half = half_kernel(gtools.get_coulG(cell, mesh=mesh), mesh)
        return dict(phiC=phiC, Mk=Mk_d, phiL=Mk_d.T @ phiC if store_phil else None,
                    j=cp.asarray(keep[jj], dtype=np.int32), i=cp.asarray(keep[ii], dtype=np.int32),
                    ones=cp.ones(r), sums=PotentialSum(mesh, w_half, blk), W=cp.zeros((r, ngrid)))

    def work(rank, st, task):
        p0, p1 = task
        target, pair, src = pair_terms(jj, ii, p0, p1)
        if store_phil:
            S = st['phiL']
        else:                                               # the batch's phiL rows only
            rows, src = np.unique(src, return_inverse=True)
            S = st['Mk'][:, cp.asarray(rows)].T @ st['phiC']
        st['sums'].add(st['W'], st['phiC'], st['phiC'], st['j'], st['i'], p0, p1, S, st['ones'],
                       target, pair, src)

    _, states = run(devices, setup, work, list(lib.prange(0, npair, blk)))
    parts = [st['W'] for st in states]
    states = None
    W = parts[0]
    with cp.cuda.Device(devices[0]):
        for rank in range(1, len(parts)):
            for n in range(r):                              # row by row from the rank's device
                W[n] += cp.asarray(parts[rank][n])
            parts[rank] = None
    each(devices, lambda rank: cp.get_default_memory_pool().free_all_blocks())
    log.timer(f'pairing potential: {npair} codensity pairs (rank {r}, '
              f'{len(devices)} device(s))', *t0)
    return W


def pair_potential_lowrank(cell, mesh, C, M, store_phil=None, devices=None, verbose=None):
    '''W_m = sum_n phiL_n W[phiC_n phiC_m] for every column m of C, CuPy (nC, ngrid) on the
    first of ``devices`` (default: current), for ``pairing_k_force_lowrank(..., W=W)`` and
    ``gpu_coulomb.ao_project`` (K[C M C^T] @ C).'''
    log = logger.new_logger(cell, verbose)
    C = np.asarray(C, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    mesh = np.asarray(mesh, dtype=int)
    return _potential(cell, mesh, C, M, np.arange(C.shape[1]), store_phil, devices, log)


def pairing_k_force_lowrank(cell, mesh, C, M, W=None, store_phil=None, devices=None,
                            verbose=None):
    '''Pairing-exchange contribution to dE/dR, NumPy (natm, 3), for X = C M C^T.

    Args:
        C : (nao, r) NumPy orbitals.
        M : (r, r) NumPy mixing matrix; its zero columns are dropped.

    Kwargs:
        W : ``pair_potential_lowrank(cell, mesh, C, M)``, when already built.
        store_phil : keep phiL = M^T phiC on the device (True) or rebuild its rows
            from phiC per block (False).  None keeps it when an FFT batch of
            gpu_mem.FFT_BATCH_MIN codensities still fits beside it.
        devices : CUDA device ids the FFT pass is dispatched over when W is built here
            (default: current).
    '''
    log = logger.new_logger(cell, verbose)
    t0 = log.init_timer()
    C = np.asarray(C, dtype=np.float64)
    M = np.asarray(M, dtype=np.float64)
    mesh = np.asarray(mesh, dtype=int)
    if W is None:
        keep = np.flatnonzero(np.abs(M).max(axis=0) > 0)
        if len(keep) == 0:
            return np.zeros((cell.natm, 3))
        W = _potential(cell, mesh, C, M, keep, store_phil, devices, log)
    else:
        keep = np.arange(C.shape[1])
    L = C @ M[:, keep]

    de = ao_force(cell, mesh, W, L)
    log.timer('pairing force: gradient-AO pass', *t0)
    return de
