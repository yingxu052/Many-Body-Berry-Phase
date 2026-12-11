"""Phase-exact fermion Gaussian overlaps using a fixed Thouless chart.

Only NumPy is required. No determinant square root is used for complex phases.
`gaussian_berry(matrices)` returns Arg prod_j <Psi_j|Psi_{j+1}> in (-pi,pi].
The closing link is included; do not duplicate the initial point in `matrices`.

Each BdG matrix has Nambu order (c, c^dagger), so positive-energy columns
(u,v) define vacuum annihilators u^dagger c+v^dagger c^dagger. A common,
randomly perturbed Bogoliubov reference removes coordinate-chart poles.
All Thouless states use the SAME reference vacuum; its phase cancels around
the closed loop. A singular chart is rejected rather than assigning a phase.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np


def pfaffian_log(a: np.ndarray) -> tuple[complex, float]:
    """Return (unit complex phase, log absolute value) of Pf(a).

    Skew Gaussian elimination with maximal row pivoting. A zero Pfaffian
    returns (0,-inf). Inputs are copied and need even dimension.
    """
    a = np.array(a, dtype=complex, copy=True)
    n = len(a)
    if a.shape != (n,n) or n % 2:
        raise ValueError('Pfaffian requires an even square matrix')
    phase, logabs = 1.+0j, 0.
    for k in range(0,n-1,2):
        p = k+1+int(np.argmax(abs(a[k,k+1:])))
        if p != k+1:
            a[[k+1,p],:] = a[[p,k+1],:]
            a[:,[k+1,p]] = a[:,[p,k+1]]
            phase = -phase
        pivot = a[k,k+1]
        magnitude = abs(pivot)
        if magnitude == 0:
            return 0j, -math.inf
        phase *= pivot/magnitude
        logabs += math.log(magnitude)
        r, s = a[k,k+2:].copy(), a[k+1,k+2:].copy()
        a[k+2:,k+2:] += (np.outer(s,r)-np.outer(r,s))/pivot
    return phase/abs(phase), logabs


@dataclass
class ThoulessState:
    z: np.ndarray
    lognorm: float
    gap: float
    min_chart_singular_value: float


def thouless_overlap(first: ThoulessState, second: ThoulessState) -> complex:
    """Normalized <first|second>, retaining its full complex sign."""
    n = len(first.z)
    eye = np.eye(n)
    phase, logabs = pfaffian_log(np.block([[second.z,-eye],
                                          [eye,-first.z.conj()]]))
    phase *= (-1)**(n*(n+1)//2)
    return complex(phase*np.exp(logabs-first.lognorm-second.lognorm))


def state_from_z(z: np.ndarray) -> ThoulessState:
    """Make a Thouless state for an already specified common reference."""
    z = np.asarray(z,complex)
    if not np.allclose(z,-z.T,atol=1e-9):
        raise ValueError('Thouless matrix must be antisymmetric')
    sv = np.linalg.svd(z,compute_uv=False)
    lognorm = .25*float(np.log1p(sv*sv).sum())
    return ThoulessState(z,lognorm,math.nan,math.nan)


def _reference_rotation(n,seed,strength):
    """Canonical Bogoliubov columns for a generic nearby even vacuum."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    z = strength*(z-z.T)/np.sqrt(2*n)
    vals, vecs = np.linalg.eigh(np.eye(n)+z@z.conj().T)
    a = (vecs/np.sqrt(vals))@vecs.conj().T
    return a, -z.conj().T@a


def states_from_bdg(matrices, seed=971, chart_tolerance=1e-9):
    """Return common-chart states and diagnostics for a gapped BdG loop.

    A random Bogoliubov reference is generated near the first vacuum. This
    supports either ground-state parity provided it stays fixed on the loop.
    The positive-mode eigenvector gauge does not affect the result.
    """
    blocks=[]
    for h in matrices:
        h = np.asarray(h,complex)
        n = len(h)//2
        e,w = np.linalg.eigh(h)
        gap = float(np.min(abs(e)))
        if gap < 1e-9 or np.sum(e>0) != n:
            raise ValueError(f'Gapless/invalid BdG state (gap={gap:g})')
        blocks.append((w[:n,n:],w[n:,n:],gap))
    if not blocks:
        raise ValueError('Empty loop')
    u0,v0,_ = blocks[0]
    best=None
    # Random perturbation prevents exact overlap zeros with the first vacuum.
    for attempt,strength in enumerate((.2,.5,1.)):
        ar,br = _reference_rotation(n,seed+attempt,strength)
        ur = u0@ar+v0.conj()@br
        vr = v0@ar+u0.conj()@br
        trial=[]
        minimum=1.
        for u,v,gap in blocks:
            ud = ur.conj().T@u+vr.conj().T@v
            vd = vr.T@u+ur.T@v
            sv = np.linalg.svd(ud,compute_uv=False)
            minimum=min(minimum,float(sv[-1]))
            trial.append((ud,vd,sv,gap))
        if best is None or minimum > best[0]:
            best=(minimum,trial,seed+attempt,strength)
        if minimum > chart_tolerance:
            break
    minimum,trial,actual_seed,strength=best
    if minimum <= chart_tolerance:
        raise ValueError(f'No nonsingular common chart (smin={minimum:g}); parity may change')
    states=[]
    max_skew=0.
    for u,v,sv,gap in trial:
        z=-np.linalg.solve(u.conj().T,v.conj().T)
        max_skew=max(max_skew,float(np.max(abs(z+z.T))))
        z=.5*(z-z.T)
        # <Z|Z> = 1/|det U|, so log ||Z|| = -1/2 log |det U|.
        states.append(ThoulessState(z,-.5*float(np.log(sv).sum()),gap,float(sv[-1])))
    diagnostics={'reference_seed':actual_seed,'reference_strength':strength,
                 'minimum_chart_singular_value':minimum,
                 'maximum_thouless_antisymmetry_error':max_skew}
    return states,diagnostics


def gaussian_berry(matrices,seed=971):
    """Return full modulo-2pi Berry phase and overlap/gap diagnostics."""
    states,diagnostics=states_from_bdg(matrices,seed=seed)
    links=np.array([thouless_overlap(s,states[(i+1)%len(states)])
                    for i,s in enumerate(states)])
    if np.min(abs(links)) < 1e-12:
        raise ValueError('Zero/near-zero neighboring overlap; refine loop')
    total=math.fsum(float(x) for x in np.angle(links))
    diagnostics.update(phase=float(np.angle(np.exp(1j*total))),
                       minimum_gap=min(s.gap for s in states),
                       minimum_link_magnitude=float(np.min(abs(links))),
                       maximum_link_magnitude=float(np.max(abs(links))),
                       total_link_phase=total,number_of_links=len(links))
    return diagnostics
