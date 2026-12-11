"""Berry holonomies of the complex-hopping BdG model using one-particle states.

For each straight seam, Fourier transform in the transverse direction, holding
the transverse boundary twist at 0 or pi. The occupied BdG determinant has
twice the Gaussian-vacuum Berry phase. Track its signed lift from the real
hopping model by evaluating relative Wilson loops for individual momentum
blocks along each leg, with endpoint overlaps connecting the two models.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import fsum
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parent / "free_fermion_code"))
from reproduce_free_fermion import SX, SY, SZ
from spatial_cut_deformation import SpatialCuts
from gaussian_overlap import gaussian_berry
from subtract_reference import protocols

ALPHA = (.17, .29)
MASS = -2.
DELTA = .25
HOPPING = (-SZ+1j*SX, -SZ+1j*SY)
PAIRING = (1j*DELTA*SZ/2, DELTA*SZ/2)
ONSITE_PAIR = -1j*DELTA*SY/2
ONSITE = np.block([[-MASS*SZ, ONSITE_PAIR], [ONSITE_PAIR.conj().T, MASS*SZ]])


def bond(axis, alpha, phi=0.):
    hop = HOPPING[axis]*np.exp(1j*(alpha[axis]+phi))
    pair = PAIRING[axis]*np.cos(phi)
    return np.block([[hop,pair],[-pair.conj(),-hop.conj()]])


def stripe(size, axis, k, alpha):
    transverse = np.exp(1j*k)*bond(1-axis,alpha)
    h = np.kron(np.eye(size),ONSITE+transverse+transverse.conj().T)
    longitudinal = bond(axis,alpha)
    for i in range(size-1):
        a,b = slice(4*i,4*i+4),slice(4*i+4,4*i+8)
        h[a,b] = longitudinal
        h[b,a] = longitudinal.conj().T
    return h


def frame(h, axis, alpha, phi):
    seam = bond(axis,alpha,phi)
    h[-4:,:4] = seam
    h[:4,-4:] = seam.conj().T
    eig, vec = eigh(h,check_finite=False,driver="evd")
    n = len(eig)//2
    gap = min(-eig[n-1],eig[n])
    if gap <= 1e-8:
        raise ValueError(f"gap closing at phi={phi}")
    return vec[:,:n].copy(),float(gap)


def stripe_geometry(phi_x, phi_y):
    """Return active axis, active twist, and fixed transverse twist."""
    if np.isclose(np.sin(phi_y),0,atol=1e-12):
        return 0,phi_x,phi_y
    if np.isclose(np.sin(phi_x),0,atol=1e-12):
        return 1,phi_y,phi_x
    raise ValueError("A compact frame requires a transverse twist of 0 or pi")


def positive_stripe_frames(size, phi_x, phi_y):
    """Compact positive-energy frame of shape (L, 4L, 2L).

    Use the x-oriented decomposition at corners, where either axis is valid.
    """
    axis,phi,transverse = stripe_geometry(phi_x,phi_y)
    frames = np.empty((size,4*size,2*size),complex)
    gap = np.inf
    seam = bond(axis,ALPHA,phi)
    n = 2*size
    for j in range(size):
        k = (2*np.pi*j+transverse)/size
        h = stripe(size,axis,k,ALPHA)
        h[-4:,:4] = seam
        h[:4,-4:] = seam.conj().T
        energies, modes = eigh(h,driver="evr",subset_by_index=[n,2*n-1],
                               overwrite_a=True,check_finite=False)
        frames[j] = modes
        gap = min(gap,float(energies[0]))
    return frames,gap


def expand_positive_stripes(frames, phi_x, phi_y):
    """Map compact momentum stripes to the real-space Nambu ordering."""
    size = len(frames)
    axis,_,transverse = stripe_geometry(phi_x,phi_y)
    n = 2*size**2
    modes = np.empty((2*n,n),complex,order="F")
    sites = np.arange(size)
    for j, frame in enumerate(frames):
        plane = np.exp(1j*(2*np.pi*j+transverse)*sites/size)/np.sqrt(size)
        # Broadcast into (transverse, longitudinal, local Nambu, band).
        block = plane[:,None,None,None]*frame.reshape(1,size,4,2*size)
        if axis == 1:
            block = block.swapaxes(0,1)
        cols = slice(2*size*j,2*size*(j+1))
        modes[:n,cols] = block[:,:,:2].reshape(n,2*size)
        modes[n:,cols] = block[:,:,2:].reshape(n,2*size)
    return modes


def link(a,b):
    phase, logmag = np.linalg.slogdet(a.conj().T@b)
    if not np.isfinite(logmag):
        raise ValueError("singular occupied-subspace overlap")
    return float(np.angle(phase))


def stripe_phases(size, axis, k, half_steps, needed_halves):
    alphas = ((0.,0.),ALPHA)
    matrices = [stripe(size,axis,k,alpha) for alpha in alphas]
    frames = {}
    gap = np.inf
    for half in needed_halves:
        for i in range(half*half_steps,(half+1)*half_steps+1):
            if i in frames:
                continue
            frames[i] = []
            for matrix,alpha in zip(matrices,alphas):
                vec, sample_gap = frame(matrix,axis,alpha,np.pi*i/half_steps)
                frames[i].append(vec)
                gap = min(gap,sample_gap)
    output = np.full((2,3),np.nan)
    for half in needed_halves:
        start,end = half*half_steps,(half+1)*half_steps
        join = link(*frames[start])-link(*frames[end])
        for mesh,stride in enumerate((4,2,1)):
            phase = fsum(link(frames[i][1],frames[i+stride][1])
                         -link(frames[i][0],frames[i+stride][0])
                         for i in range(start,end,stride))
            output[half,mesh] = np.angle(np.exp(1j*(phase+join)))/(2*np.pi)
    return output,gap


def block_scan(size, half_steps, workers):
    jobs = [(axis,j,twist) for axis in (0,1) for twist in (0,1) for j in range(size)]

    def solve(job):
        axis,j,twist = job
        halves = (0,1) if twist == 0 else ((1,) if axis == 0 else (0,))
        return stripe_phases(size,axis,(2*j+twist)*np.pi/size,half_steps,halves)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(solve,jobs))
    phase = np.array([result[0] for result in rows]).reshape(2,2,size,2,3)
    # Take the conjugate-boundary momentum difference before summing, so a
    # large common contribution does not obscure the very small residual.
    difference = (phase[0,1,:,1]-phase[0,0,:,1])+(phase[1,1,:,0]-phase[1,0,:,0])
    residual = np.array([fsum(column) for column in difference.T])
    ref = np.array([fsum(column) for column in phase[:,0].reshape(-1,3).T])
    return np.column_stack((ref-.5+residual,ref,residual)),min(row[1] for row in rows)


def extrapolate(values):
    first = (4*values[1:]-values[:-1])/3
    return (16*first[-1]-first[-2])/15,abs(first[-1]-first[-2])


def complex_torus(size):
    torus = SpatialCuts(size)
    # SpatialCuts stores all positive x bonds before all positive y bonds.
    torus.bonds = [(a,b,hop*np.exp(1j*ALPHA[i//size**2]),pair,ax,ay)
                   for i,(a,b,hop,pair,ax,ay) in enumerate(torus.bonds)]
    return torus


def verify(size, steps):
    torus = complex_torus(size)
    paths = protocols(steps)
    dense = [gaussian_berry([torus.matrix(MASS,DELTA,*p) for p in paths[label]])["phase"]/np.pi
             for label in ("crossing","reference")]
    rows,_ = block_scan(size,steps//4,1)
    block = rows[-1,:2]
    error = (block-dense+1)%2-1
    print(json.dumps({"L":size,"steps":steps,"Pfaffian":dense,
                      "BdG_blocks":block.tolist(),"difference_in_pi":error.tolist()}))
    np.testing.assert_allclose(error,0,atol=5e-12,rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes",type=int,nargs="+",default=[6,8,10,12,16,20,24,30,40,50])
    parser.add_argument("--half-steps",type=int,default=32)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--output",type=Path,default=Path("output/complex_hopping_bdg.jsonl"))
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    if args.half_steps<4 or args.half_steps%4:
        parser.error("--half-steps must be a positive multiple of four")
    if args.verify:
        verify(6,args.half_steps*4)
        return
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open("x") as output:
        for size in args.sizes:
            start = time.perf_counter()
            values,gap = block_scan(size,args.half_steps,args.workers)
            continuum,error = extrapolate(values)
            row = dict(L=size,alpha=ALPHA,m=MASS,delta_p=DELTA,delta_s=DELTA/2,
                       columns=["C/pi","R/pi","(C-R)/pi+1/2"],
                       steps_per_cycle=[args.half_steps*j for j in (1,2,4)],
                       discrete=values.tolist(),continuum=continuum.tolist(),
                       refinement_shift=error.tolist(),sampled_gap=gap,
                       seconds=time.perf_counter()-start)
            print(json.dumps(row),flush=True)
            output.write(json.dumps(row)+"\n")
            output.flush()


if __name__ == "__main__":
    main()
