'''Gamma-point GDF on the GPU from the compressed AO cderi of a built gpu4pyscf GDF.

The ``cderi_*`` functions read it (active-orbital factors L[P, p, q], pair factors, fits of
densities); :func:`build_tiered_gdf` builds it and can split it between device memory, mapped
host memory and a scratch file (:class:`TieredCderi`).  Real orbitals, 3D cells, Gamma point.
'''

import os
import tempfile
import weakref

import numpy as np
import cupy as cp
from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.df.df import make_auxcell
from pyscf.pbc.lib.kpts_helper import is_zero
from gpu4pyscf.lib.cupy_helper import empty_mapped
from gpu4pyscf.pbc.df import ft_ao
from gpu4pyscf.pbc.df.int3c2e import SRInt3c2eOpt
from gpu4pyscf.pbc.df.rsdf_builder import (_guess_omega, _precontract_j2c_aux_coeff,
                                           _weighted_coulG_kpts)

from lib_pprpa.gpu_mem import empty_pinned, free_bytes, plan_budget
from lib_pprpa.pair_operator import pack_offset
from lib_pprpa.pprpa_eri_gpu import gdf_pair_factors

__all__ = ['TieredCderi', 'build_tiered_gdf', 'cderi_active_factors', 'cderi_blocks',
           'cderi_fit', 'cderi_metric_factor', 'cderi_pair_exchange', 'cderi_pair_factors',
           'gamma_cderi']

# cudaMemcpyDefault: the direction follows from the (unified) addresses
_MEMCPY_DEFAULT = 4

# share of max_memory a tiered cderi leaves to the rest of the run (the Davidson subspace, the
# gradient's nao^2 matrices, the CPU reference objects)
_HOST_RESERVE = 0.1

# G vectors per long-range block are a multiple of this (gpu4pyscf's Gblksize alignment).
_G_ALIGN = 32

# src[P * sp + k * sk] (AO pair P of cderi row k) into the symmetric AO slab
# slab[k, i, j] = slab[k, j, i], (i, j) = (rows[P], cols[P]); one thread per (k, P)
_SCATTER = cp.ElementwiseKernel(
    'raw T src, raw int64 rows, raw int64 cols, int64 npair, int64 sp, int64 sk, int64 nao',
    'raw T slab',
    '''
    const long long k = i / npair;
    const long long P = i - k * npair;
    const long long base = k * nao * nao;
    slab[base + rows[P] * nao + cols[P]] = src[P * sp + k * sk];
    slab[base + cols[P] * nao + rows[P]] = src[P * sp + k * sk];
    ''',
    'pprpa_gdf_scatter_pairs')


def cderi_active_factors(gpu_df, mo_act, max_memory=None, verbose=None):
    '''GDF factors of the active orbitals ``mo_act`` (nao, n) from the compressed AO cderi of a
    built gpu4pyscf Gamma-point GDF object ``gpu_df`` (``gpu_df.build()``, as its SCF does).

    The integrals are not evaluated again: rows of the host cderi (metric applied) go to the
    device a block at a time, are unpacked into a dense AO slab as gpu4pyscf's
    ``loop_gamma_point`` does, and are transformed per function.

    Kwargs:
        max_memory : device bytes the blocks may fill (default: the free device memory).
    Returns:
        A pinned NumPy array (naux, n, n), with (P|pq) = sum_P L[P, p, q] L[P, r, s].
    '''
    log = logger.new_logger(gpu_df.cell, verbose)
    t0 = log.init_timer()
    naux = gamma_cderi(gpu_df).shape[0]
    C = cp.asarray(mo_act, dtype=np.float64)
    n = C.shape[1]
    out = empty_pinned((naux, n, n))
    # per function besides its cderi row and slab: its factor
    for p0, p1, _, blk in cderi_blocks(gpu_df, 8 * n * n, max_memory=max_memory, verbose=log):
        _mo_transform(blk, C).get(out=out[p0:p1])
    log.timer('GDF active factors from cderi', *t0)
    return out


def cderi_pair_factors(gpu_df, mo_act, nocc, max_memory=None, verbose=None):
    '''Packed pair factors of the active orbitals ``mo_act`` (nao, nocc + nvir), occupied first,
    from the cderi of a built gpu4pyscf Gamma-point GDF object, on the device, for
    ``pprpa_eri_gpu.pair_operator_from_factors``: the blocks of ``gdf_pair_factors`` (its pair
    orders), filled an aux block at a time with no (naux, n, n) array on the host.
    '''
    log = logger.new_logger(gpu_df.cell, verbose)
    t0 = log.init_timer()
    naux = gamma_cderi(gpu_df).shape[0]
    C = cp.asarray(mo_act, dtype=np.float64)
    n = C.shape[1]
    nvir = n - nocc
    # allocated before the blocks, whose plan takes the free memory
    F = {key: cp.empty((npq, naux)) for key, npq in
         (('vv', pack_offset(nvir)), ('oo', pack_offset(nocc)), ('ov', nocc * nvir))}
    # per function besides its cderi row and slab: its factor and the gathered pairs
    for p0, p1, _, blk in cderi_blocks(gpu_df, 16 * n * n, max_memory=max_memory, verbose=log):
        part = gdf_pair_factors(_mo_transform(blk, C), nocc)
        for key, Fk in part.items():
            F[key][:, p0:p1] = Fk
        part = None
    log.timer('GDF pair factors from cderi', *t0)
    return F


def cderi_pair_exchange(gpu_df, orbp, M, max_memory=None, verbose=None):
    '''K[D] orbp for the pair density D = orbp M orbp^T of rank <= n, with ``orbp`` (nao, n) and
    any ``M`` (n, n), from the cderi of a built gpu4pyscf Gamma-point GDF object: its ``get_jk``
    exchange K[D] = sum_P L_P D L_P (exxdiv=None, any hermi) times orbp, with no (nao, nao) K.

    One pass over the cderi rows: per function A_P = L_P orbp (nao, n), B_P = orbp^T A_P and
    K[D] orbp = sum_P A_P (M B_P).

    Kwargs:
        max_memory : device bytes the blocks may fill (default: the free device memory).
    Returns:
        A CuPy array (nao, n).
    '''
    log = logger.new_logger(gpu_df.cell, verbose)
    t0 = log.init_timer()
    nao = gpu_df.cell.nao
    C = cp.asarray(orbp, dtype=np.float64)
    M = cp.asarray(M, dtype=np.float64)
    n = C.shape[1]
    if C.shape != (nao, n) or M.shape != (n, n):
        raise ValueError(f'orbp ({nao}, n) and M (n, n), got {C.shape} and {M.shape}')
    out = cp.zeros((nao, n))
    # per function besides its cderi row and slab: A_P, A_P M B_P, B_P and M B_P
    for p0, p1, _, blk in cderi_blocks(gpu_df, 8 * (2 * nao * n + 2 * n * n),
                                       max_memory=max_memory, verbose=log):
        nb = p1 - p0
        A = (blk.reshape(nb * nao, nao) @ C).reshape(nb, nao, n)
        out += cp.matmul(A, cp.matmul(M, cp.matmul(C.T, A))).sum(axis=0)
        A = None
    log.timer('GDF pair exchange from cderi', *t0)
    return out


def cderi_fit(gpu_df, dms, pairs, out, max_memory=None, verbose=None):
    '''The density fit the GDF energy derivatives need, from the compressed AO cderi
    L = C^T (raw|pq) of a built gpu4pyscf Gamma-point GDF object ``gpu_df`` in one pass.

    dms : (nj, nao, nao) symmetric densities in the original AO order.
    pairs : [(a, b)] of (nao, ra) and (nao, rb) matrices in the original AO order; a None
        stands for the identity (ra = nao, the half transform L_P b).
    out : per pair a CuPy array (n >= naux, ra, rb) whose rows [:naux] take the block.
    Kwargs:
        max_memory : device bytes the blocks may fill (default: the free device memory).
    Returns:
        rho (nj, naux) with rho[t, P] = sum_pq L[P, pq] dms[t, p, q], and per pair the rows
        out[i][:naux] = a^T L_P b, both in the cderi's auxiliary basis.
    '''
    log = logger.new_logger(gpu_df.cell, verbose)
    t0 = log.init_timer()
    naux = gamma_cderi(gpu_df).shape[0]
    nao = gpu_df.cell.nao
    dms = cp.asarray(dms, dtype=np.float64).reshape(-1, nao * nao)
    nj = dms.shape[0]
    pairs = [(None if a is None else cp.asarray(a, dtype=np.float64),
              cp.asarray(b, dtype=np.float64)) for a, b in pairs]
    rho = cp.zeros((nj, naux))
    shapes = [(nao if a is None else a.shape[1], b.shape[1]) for a, b in pairs]
    if len(out) != len(pairs) or any(o.shape[0] < naux or o.shape[1:] != s
                                     for o, s in zip(out, shapes)):
        raise ValueError(f'cderi_fit: out must hold ({naux}, ra, rb) per pair')
    blocks = [o[:naux] for o in out]
    rb_max = max([b.shape[1] for _, b in pairs], default=0)
    # per function besides its cderi row and slab: the half-transformed slab of one pair
    for p0, p1, _, blk in cderi_blocks(gpu_df, 8 * nao * rb_max, max_memory=max_memory,
                                       verbose=log):
        if nj:
            rho[:, p0:p1] = dms.dot(blk.reshape(p1 - p0, nao * nao).T)
        for (a, b), fit in zip(pairs, blocks):
            if a is None:
                cp.matmul(blk, b, out=fit[p0:p1])
            else:
                cp.matmul(a.T, cp.matmul(blk, b), out=fit[p0:p1])
    log.timer('GDF fit from cderi', *t0)
    return rho, blocks


def cderi_metric_factor(with_df):
    '''The metric factor C (naux_cart, naux) of with_df's cderi L = C^T (raw|pq), the one its
    rows were fitted with, which a :class:`TieredCderi` from :func:`build_tiered_gdf` keeps.
    It is not recomputed: C holds j2c's eigenvectors, whose signs and rotations within
    degenerate subspaces follow j2c's roundoff, and gpu4pyscf sizes j2c's Fourier blocks from
    the free device memory.'''
    store = with_df._cderi[0]
    coeff = getattr(store, 'aux_coeff', None) if isinstance(store, TieredCderi) else None
    if coeff is None:
        raise ValueError("with_df's cderi keeps no metric factor: build it with "
                         "lib_pprpa.gpu_gdf.build_tiered_gdf, not gpu4pyscf's GDF.build")
    return coeff


class TieredCderi:
    '''Gamma-point cderi (naux, npair) with rows [0, ndev) in device memory, [ndev, ndev + nhost)
    in mapped host memory and the rest in a scratch file, one (nfile, p1 - p0) chunk per pair
    column batch [p0, p1).  The file goes through the page cache, which the kernel reclaims under
    memory pressure, so spare host memory speeds its reads up.  ``store[p0:p1]`` returns those
    rows as a CuPy array on the current device, which is all gpu4pyscf's GDF readers ask of
    ``with_df._cderi[0]`` (``loop_gamma_point``, ``loop``, ``get_naoaux``).

    ``aux_coeff`` is the metric factor C (naux_cart, naux) the rows L = C^T (raw|pq) were fitted
    with, in host memory, which :func:`build_tiered_gdf` sets.  gpu4pyscf's own build keeps no
    C, and a recomputed one differs: its eigenvectors' signs and their rotations in degenerate
    subspaces follow the roundoff of j2c, whose Fourier blocks gpu4pyscf sizes from the free
    device memory.
    '''

    def __init__(self, naux, npair, ndev, nhost, scratch_dir=None):
        if ndev + nhost > naux:
            raise ValueError('more device and host rows than auxiliary functions')
        self.shape = (naux, npair)
        self.aux_coeff = None
        self.dtype = np.dtype(np.float64)
        self.ndim = 2
        self.ndev, self.nhost, self.nfile = ndev, nhost, naux - ndev - nhost
        self.dev = cp.empty((ndev, npair))
        self.host = empty_mapped((nhost, npair)) if nhost else None
        self.batches = []
        self.fd = None
        if self.nfile:
            fd, path = tempfile.mkstemp(prefix='pprpa_cderi_', dir=scratch_dir or lib.param.TMPDIR)
            os.unlink(path)
            self.fd = fd
            weakref.finalize(self, os.close, fd)

    @property
    def nbytes(self):
        return self.shape[0] * self.shape[1] * 8

    def release_device(self):
        '''Free the device rows for the caller's last passes; reading them afterwards raises.'''
        self.dev = None

    def store(self, j3c, p0, p1):
        '''Write the columns [p0, p1) of every row from the device array j3c (naux, p1 - p0).'''
        npair = self.shape[1]
        w = p1 - p0
        j3c = cp.ascontiguousarray(j3c)
        h0, f0 = self.ndev, self.ndev + self.nhost
        stream = cp.cuda.get_current_stream().ptr
        if self.ndev:
            cp.cuda.runtime.memcpy2DAsync(self.dev.data.ptr + p0 * 8, npair * 8, j3c.data.ptr,
                                          w * 8, w * 8, self.ndev, _MEMCPY_DEFAULT, stream)
        if self.nhost:
            cp.cuda.runtime.memcpy2DAsync(self.host.ctypes.data + p0 * 8, npair * 8,
                                          j3c[h0:].data.ptr, w * 8, w * 8, self.nhost,
                                          _MEMCPY_DEFAULT, stream)
        if self.nfile:
            chunk = j3c[f0:].get()
            _pwrite_all(self.fd, chunk, self.nfile * p0 * 8)
            self.batches.append((p0, p1))
        cp.cuda.get_current_stream().synchronize()

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError('TieredCderi supports contiguous row slices only')
        q0, q1 = key.indices(self.shape[0])[:2]
        q1 = max(q0, q1)
        npair = self.shape[1]
        if self.dev is None and q0 < self.ndev:
            raise RuntimeError('the device rows of this cderi were released (release_device)')
        same_device = self.dev is not None and self.dev.device.id == cp.cuda.Device().id
        if q1 <= self.ndev and same_device:
            return self.dev[q0:q1]
        out = cp.empty((q1 - q0, npair))
        h0, f0 = self.ndev, self.ndev + self.nhost
        if q0 < h0:
            r1 = min(q1, h0)
            out[:r1 - q0].data.copy_from_device(self.dev[q0:r1].data, (r1 - q0) * npair * 8)
        if q0 < f0 and q1 > h0:
            r0, r1 = max(q0, h0), min(q1, f0)
            out[r0 - q0:r1 - q0].set(self.host[r0 - h0:r1 - h0])
        if q1 > f0:
            r0 = max(q0, f0)
            nr = q1 - r0
            for p0, p1 in self.batches:
                w = p1 - p0
                buf = np.empty((nr, w))
                off = (self.nfile * p0 + (r0 - f0) * w) * 8
                _pread_all(self.fd, buf, off)
                out[r0 - q0:, p0:p1] = cp.asarray(buf)
        return out


def _pwrite_all(fd, a, off):
    '''os.pwrite of all of ``a`` (one call writes at most ~2 GB on Linux).'''
    mv = memoryview(a).cast('B')
    while mv:
        k = os.pwrite(fd, mv, off)
        mv, off = mv[k:], off + k


def _pread_all(fd, a, off):
    '''os.preadv into all of ``a``.'''
    mv = memoryview(a).cast('B')
    while mv:
        k = os.preadv(fd, [mv], off)
        if k == 0:
            raise EOFError('cderi scratch file is shorter than expected')
        mv, off = mv[k:], off + k


# Adapted from gpu4pyscf's rsdf_builder.compressed_cderi_j_only (commit d65bd284) under the
# Apache License 2.0; Copyright 2025-2026 The PySCF Developers.
def build_tiered_gdf(gpu_df, device_bytes=0, max_memory=None, scratch_dir=None, host_bytes=None,
                     verbose=None):
    '''Build the Gamma-point cderi of the gpu4pyscf GDF object ``gpu_df`` (what
    ``gpu_df.build(j_only=False)`` does) into a :class:`TieredCderi`: the first
    ``device_bytes`` of rows on the current device, the next rows in mapped host memory as far
    as ``max_memory`` (MB, default ``gpu_df.max_memory``) allows beside what the process
    already holds and a reserve (``_HOST_RESERVE``) for the rest of the run, the remaining rows
    in a file under ``scratch_dir`` (default ``lib.param.TMPDIR``).  ``host_bytes`` sets the
    host share directly instead (``np.inf``: every row past the device in host memory, as
    gpu4pyscf's build keeps them).  The integrals, their order and the attributes set on
    ``gpu_df`` are those of gpu4pyscf's build; the store also keeps the metric factor the rows
    were fitted with (``TieredCderi.aux_coeff``, :func:`cderi_metric_factor`).  3D cells, Gamma
    point, no range separation.
    '''
    cell = gpu_df.cell
    log = logger.new_logger(cell, verbose)
    t0 = log.init_timer()
    if cell.dimension != 3 or not gpu_df.is_gamma_point or not is_zero(gpu_df.kpts):
        raise NotImplementedError('build_tiered_gdf supports 3D Gamma-point cells only')
    if cell.omega != 0:
        raise NotImplementedError('build_tiered_gdf does not support range-separated cells')
    gpu_df._j_only = False
    gpu_df.check_sanity()
    auxcell = make_auxcell(cell, gpu_df.auxbasis, gpu_df.exp_to_discard)
    gpu_df.auxcell = auxcell
    gpu_df.nao = cell.nao
    gpu_df._omega = cell.omega
    gpu_df.kmesh = [1] * 3

    opt, rsdf_omega, aux_coeff = _rsdf_setup(cell, auxcell, gpu_df.linear_dep_threshold)
    scell = opt.cell
    naux_cart, naux = aux_coeff.shape
    mapping, diag = opt.pair_and_diag_indices()
    npair = len(mapping)
    row_bytes = 8 * npair
    ndev = min(naux, int(device_bytes) // row_bytes)
    if host_bytes is None:
        max_memory = gpu_df.max_memory if max_memory is None else max_memory
        host_bytes = max(0, (max_memory * (1 - _HOST_RESERVE) - lib.current_memory()[0]) * 1e6)
    nhost = naux - ndev if np.isinf(host_bytes) else min(naux - ndev, int(host_bytes) // row_bytes)
    store = TieredCderi(naux, npair, ndev, nhost, scratch_dir)
    store.aux_coeff = aux_coeff.get()
    log.info('GDF cderi naux=%d nao_pairs=%d: %d rows on the device (%.1f GB), %d in host '
             'memory (%.1f GB), %d in a scratch file (%.1f GB)', naux, npair,
             ndev, ndev * row_bytes * 1e-9, nhost, nhost * row_bytes * 1e-9,
             store.nfile, store.nfile * row_bytes * 1e-9)

    mesh = opt.mesh
    Gv, auxG = _lr_aux(opt, rsdf_omega)
    ngrids = len(Gv)
    auxG = aux_coeff.T.dot(auxG)
    budget = plan_budget(free_bytes())
    # per AO pair of a batch: the int3c2e output (complex, as gpu4pyscf's evaluator writes it),
    # the fitted rows and the slack of gpu4pyscf's sizing (naux_cart * 16 * 4 per pair)
    batch = min(npair, budget // (naux_cart * 16 * 4))
    if batch < 1:
        raise MemoryError('tiered GDF build: no room for one AO pair')
    agg = scell.aggregate_shl_pairs(opt.bas_ij_cache, ft_ao.ft_ao_scheme()[0])
    eval_j3c, _, pair_offsets = opt.int3c2e_evaluator(
        ao_pair_batch_size=batch, bas_ij_aggregated=agg)[:3]
    eval_ft = _ft_evaluator(opt, batch, agg, pair_offsets)
    gblk = (budget - naux_cart * batch * 32) // (16 * (batch + naux * 2)) // _G_ALIGN * _G_ALIGN
    if gblk < _G_ALIGN:
        raise MemoryError(f'tiered GDF build: no room for {_G_ALIGN} G vectors')
    gblk = min(gblk, ngrids)
    log.debug('tiered GDF build: %d pair batches of <= %d, LR mesh %s in blocks of %d G',
              len(pair_offsets) - 1, batch, list(mesh), gblk)
    buf0 = cp.empty(naux * batch)
    buf1 = cp.empty(batch * naux_cart, dtype=np.complex128)
    buf2 = cp.empty(batch * gblk, dtype=np.complex128)
    for b in range(len(pair_offsets) - 1):
        j3c = eval_j3c(shl_pair_batch_id=b, out=buf1)
        if j3c.size == 0:
            continue
        w = j3c.shape[0]
        fit = cp.ndarray((naux, w), memptr=buf0.data)
        aux_coeff.T.dot(j3c.sum(axis=1).T, out=fit)
        tmp = cp.ndarray((naux, w), dtype=np.complex128, memptr=buf1.data)
        for G0, G1 in lib.prange(0, ngrids, gblk):
            pqG = eval_ft(Gv[G0:G1], b, out=buf2)
            fit += auxG[:, G0:G1].dot(pqG.T, out=tmp).real
        store.store(fit, int(pair_offsets[b]), int(pair_offsets[b + 1]))
    buf0 = buf1 = buf2 = auxG = None
    gpu_df._cderi = {0: store}
    gpu_df._cderip = None
    gpu_df._cderi_idx = (cp.asarray(mapping), cp.asarray(diag))
    log.timer('tiered GDF build', *t0)
    return gpu_df


def _scatter_pairs(slab, src, rows, cols):
    '''Write the AO pairs of the cderi rows ``src`` (nk, npair) into slab[k], both triangles.'''
    src = cp.ascontiguousarray(src)
    npair = rows.size
    _SCATTER(src, rows, cols, npair, 1, npair, slab.shape[-1], slab, size=src.size)


def _rsdf_setup(cell, auxcell, linear_dep_threshold):
    '''(opt, rsdf_omega, aux_coeff) of gpu4pyscf's Gamma-point GDF build: the short-range
    int3c2e optimiser, its range-separation omega and the metric's aux coefficients
    (naux_cart, naux), as ``rsdf_builder.compressed_cderi_j_only`` sets them up.'''
    rsdf_omega = _guess_omega(cell)
    opt = SRInt3c2eOpt(cell, auxcell, omega=-rsdf_omega, bvk_kmesh=np.ones(3, dtype=int)).build()
    aux_coeff = cp.asarray(_precontract_j2c_aux_coeff(opt.auxcell, None, 0, rsdf_omega,
                                                      linear_dep_threshold)[0][0])
    return opt, rsdf_omega, aux_coeff


def _lr_aux(opt, rsdf_omega):
    '''(Gv, auxG): the G vectors of the rsdf mesh and the raw aux functions' Fourier
    transforms weighted by the long-range kernel, conj(FT[P](G)) coulG(G) (naux_cart, nG).'''
    Gv = opt.cell.get_Gv(opt.mesh)
    auxG = ft_ao.ft_ao(opt.auxcell, Gv).T.conj()
    auxG *= cp.asarray(_weighted_coulG_kpts(opt.auxcell, opt.mesh, 0, rsdf_omega)).ravel()
    return Gv, auxG


def _ft_evaluator(opt, pair_blk, agg, pair_offsets):
    '''The AO-pair Fourier evaluator in the pair batches of the int3c2e evaluator.'''
    eval_ft, ft_offsets = ft_ao.FTOpt.from_intopt(opt).ft_evaluator(
        pair_blk, bas_ij_aggregated=agg)
    if not np.array_equal(np.asarray(pair_offsets), np.asarray(ft_offsets)):
        raise RuntimeError('int3c2e and FT pair batches differ')
    return eval_ft


def gamma_cderi(gpu_df):
    '''The compressed Gamma-point cderi (naux, nao_pairs) of the built gpu4pyscf GDF ``gpu_df``
    (``gpu_df._cderi[0]``: host rows, a CuPy array or a :class:`TieredCderi`).'''
    if gpu_df._cderi is None:
        raise ValueError('gpu_df holds no cderi (gpu_df.build())')
    if gpu_df.cell.dimension != 3 or not is_zero(gpu_df.kpts):
        raise NotImplementedError('the GDF cderi readers support 3D Gamma-point cells only')
    return gpu_df._cderi[0]


def cderi_blocks(gpu_df, per_row=0, q0=0, q1=None, unpack=True, packed=False, max_memory=None,
                 verbose=None):
    '''(p0, p1, rows, slab) over the cderi rows [q0, q1) (default: all) of the built gpu4pyscf
    Gamma-point GDF ``gpu_df``: with ``packed`` the packed rows (p1 - p0, nao_pairs) on the
    device, with ``unpack`` the dense AO slabs slab[k] (nao, nao) as gpu4pyscf's
    ``loop_gamma_point`` unpacks them, None otherwise.  A block has as many rows as fit
    ``max_memory`` (default: the planned share of the free device memory) with their packed
    rows (twice with ``packed``: the next block is read while the caller holds the last), their
    slabs and ``per_row`` more bytes each.  The slab buffer is reused: callers only read it.'''
    log = logger.new_logger(gpu_df.cell, verbose)
    cderi = gamma_cderi(gpu_df)
    naux, npair = cderi.shape
    q1 = naux if q1 is None else q1
    if q1 <= q0:
        return
    nao = gpu_df.cell.nao
    budget = plan_budget(free_bytes()) if max_memory is None else int(max_memory)
    row = 8 * npair * (2 if packed else 1) + (8 * nao * nao if unpack else 0) + per_row
    nb = min(q1 - q0, budget // row)
    if nb < 1:
        raise MemoryError('GDF cderi blocks: no room for one cderi row')
    log.debug('GDF cderi rows [%d, %d) of %d, nao_pairs=%d, in blocks of %d, unpacked %s',
              q0, q1, naux, npair, nb, unpack)
    if unpack:
        rows, cols = cp.divmod(cp.asarray(gpu_df._cderi_idx[0], dtype=np.int64), nao)
        # zeroed once: every block writes the same pairs
        slab = cp.zeros((nb, nao, nao))
    for p0, p1 in lib.prange(q0, q1, nb):
        blk = cp.asarray(cderi[p0:p1])
        s = None
        if unpack:
            s = slab[:p1 - p0]
            _scatter_pairs(s, blk, rows, cols)
        if not packed:
            blk = None
        yield p0, p1, blk, s
        blk = s = None


def _mo_transform(slabs, C):
    '''C^T slabs[k] C (nk, n, n) on the device.'''
    out = cp.empty((len(slabs), C.shape[1], C.shape[1]))
    for k in range(len(slabs)):
        out[k] = C.T @ (slabs[k] @ C)
    return out
