"""Finite-volume Gutzwiller overlaps via a one-body filter and positive expansion.

The on-cell identity is exp(-2g n_c n_d) = exp(-2g n_c) (1 + b Q),
where Q = n_c (1 - n_d), b = exp(2g) - 1. The filter exp(-g sum n_c)
is absorbed on each side into Gaussian states, leaving a nonalternating
subset expansion. Independent-site and pair terms are control variates.

For straight complex-hopping cuts, new caches store transverse-momentum
frames, using L times less storage than dense real-space frames. Links
within the same Fourier basis use block Gaussian solves. Basis changes at
corners use real-space sewing. Existing dense caches are still readable.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import comb, fsum
from pathlib import Path
import sys

import numpy as np
from numba import njit
from scipy.linalg import eigh, lu_factor, lu_solve

sys.path.insert(0,str(Path(__file__).resolve().parent / "free_fermion_code"))
from spatial_cut_deformation import SpatialCuts, cut_shapes
from subtract_reference import protocols


def summarize(links, c, r):
    angles = np.angle(links)
    cross = np.sum(angles[..., c], axis=-1)
    reference = np.sum(angles[..., r], axis=-1)
    return np.angle(np.exp(1j*np.stack([cross, reference, cross-reference], axis=-1))) / np.pi


def path_graph(steps):
    paths = protocols(steps)
    loops = [paths["crossing"], paths["reference"]]
    loops = [np.rint(path * steps / (4*np.pi)).astype(int) % (steps//2) for path in loops]
    vertices = [list(map(tuple, loop)) for loop in loops]
    cycles = [list(zip(loop, loop[1:] + loop[:1])) for loop in vertices]
    edges = list(dict.fromkeys(edge for loop in cycles for edge in loop))
    indices = {edge: i for i, edge in enumerate(edges)}
    return edges, [np.array([indices[edge] for edge in loop]) for loop in cycles]


def prepare(size, steps, directory, workers, complex_hopping=False, disorder=0., disorder_seed=971):
    if disorder < 0:
        raise ValueError("Disorder width must be nonnegative.")
    compact = complex_hopping and disorder == 0
    if complex_hopping:
        from complex_hopping_braiding import ALPHA, complex_torus, positive_stripe_frames
        model = {"shape": "straight", "alpha": list(ALPHA)}
        if not compact:
            torus = complex_torus(size)
    else:
        torus = SpatialCuts(size, *cut_shapes(size)["both_jagged"])
        model = {"shape": "both_jagged"}
    if disorder:
        rng = np.random.default_rng(disorder_seed)
        onsite = np.repeat(rng.uniform(-disorder/2,disorder/2,size**2),2)
        disorder_diagonal = np.r_[onsite,-onsite]
        model.update(disorder_width=disorder,disorder_seed=disorder_seed)
    metadata = dict(model, size=size, steps=steps)
    manifest = directory/"model.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != metadata:
            raise ValueError(f"Cached model or grid differs in {directory}")
    elif (complex_hopping or disorder) and directory.exists() and any(directory.iterdir()):
        raise ValueError("Use a fresh cache for the modified hopping or onsite potential.")
    edges, _ = path_graph(steps)
    points = list(dict.fromkeys(point for edge in edges for point in edge))
    points.sort(key=lambda xy: any(p % 2 for p in xy))
    directory.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(metadata))

    def save(point):
        x,y = point
        mode_path = directory / f"{x}_{y}.npy"
        gap_path = directory / f"{x}_{y}.txt"
        if mode_path.exists() and gap_path.exists():
            return
        angles = np.array(point)*4*np.pi/steps
        if compact:
            modes,gap = positive_stripe_frames(size,*angles)
        else:
            h = np.asfortranarray(torus.matrix(-2.,.25,*angles))
            if disorder:
                h[np.diag_indices_from(h)] += disorder_diagonal
            n = len(h)//2
            energies,modes = eigh(h,driver="evr",subset_by_index=[n,2*n-1],
                                  overwrite_a=True,check_finite=False)
            gap = float(energies[0])
        if gap <= .01:
            raise ValueError(f"gap closing at {point}")
        temporary = mode_path.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            np.save(stream,modes)
        temporary.replace(mode_path)
        temporary = gap_path.with_suffix(".tmp")
        temporary.write_text(str(gap))
        temporary.replace(gap_path)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(save, points), 1):
            if i % 20 == 0 or i == len(points):
                print(f"Cached Gaussian states: {i}/{len(points)}", flush=True)


@njit(nogil=True, cache=True)
def subset_pfaffian(wick, sites, scratch):
    size = 4*len(sites)
    for i in range(size):
        for j in range(i+1, size):
            value = wick[4*sites[i//4]+i%4, 4*sites[j//4]+j%4]
            scratch[i,j], scratch[j,i] = value, -value
    return pfaffian_elimination(scratch,size)


@njit(nogil=True, cache=True)
def pfaffian_elimination(scratch, size):
    """Eliminate an assembled skew-symmetric leading principal block."""
    pf = 1.+0j
    for i in range(0,size,2):
        j0 = i+1
        for j in range(i+2,size):
            if abs(scratch[i,j]) > abs(scratch[i,j0]):
                j0 = j
        if scratch[i,j0] == 0:
            return 0j
        if j0 != i+1:
            for j in range(i,size):
                scratch[i+1,j],scratch[j0,j] = scratch[j0,j],scratch[i+1,j]
            for j in range(i,size):
                scratch[j,i+1],scratch[j,j0] = scratch[j,j0],scratch[j,i+1]
            pf = -pf
        pivot = scratch[i,i+1]
        pf *= pivot
        for j in range(i+2,size):
            left,right = scratch[i+1,j]/pivot,scratch[i,j]/pivot
            for k in range(j+1,size):
                scratch[j,k] += left*scratch[i,k]-right*scratch[i+1,k]
                scratch[k,j] = -scratch[j,k]
    return pf


@njit(nogil=True, cache=True)
def exact_pairs(wick):
    n = len(wick)//4
    indices = np.empty(2, np.int64)
    scratch = np.zeros((8,8), np.complex128)
    local = np.empty(n, np.complex128)
    for i in range(n):
        indices[0] = i
        local[i] = subset_pfaffian(wick,indices[:1],scratch)
    pairs = np.zeros((n,n), np.complex128)
    for i in range(n):
        indices[0] = i
        for j in range(i+1,n):
            indices[1] = j
            pairs[i,j] = subset_pfaffian(wick,indices,scratch)-local[i]*local[j]
    return local,pairs


@njit(nogil=True, cache=True)
def sample_residuals(wick, local, pairs, orders, subsets, batches):
    width = 4*subsets.shape[1]
    scratch = np.zeros((width,width), np.complex128)
    results = np.zeros(batches, np.complex128)
    for sample in range(len(orders)):
        k, batch, weight = orders[sample]
        sites = subsets[sample,:int(k)]
        independent = 1.+0j
        for i in sites:
            independent *= local[i]
        control = independent
        for a in range(len(sites)):
            i = sites[a]
            for c in range(a+1,len(sites)):
                j = sites[c]
                if abs(local[i]*local[j]) > 1e-20:
                    excluding_pair = independent/(local[i]*local[j])
                else:
                    excluding_pair = 1.+0j
                    for d in range(len(sites)):
                        if d != a and d != c:
                            excluding_pair *= local[sites[d]]
                control += pairs[i,j]*excluding_pair
        results[int(batch)] += weight*(subset_pfaffian(wick,sites,scratch)-control)
    return results


def draw_subsets(n, b, max_order, samples, batches, seed):
    rng = np.random.default_rng(seed)
    schedule = {k:max(4,samples//(3**max(0,k-4))) for k in range(3,max_order+1)}
    length = batches*sum(schedule.values())
    orders = np.empty((length,3))
    rows = np.zeros((length,max_order),dtype=np.int32)
    offset = 0
    for k,count in schedule.items():
        total = count*batches
        orders[offset:offset+total,0] = k
        orders[offset:offset+total,1] = np.repeat(np.arange(batches),count)
        orders[offset:offset+total,2] = comb(n,k)*b**k/count
        # Chunk the random-key grid while preserving the original RNG stream.
        for start in range(0,total,64):
            block = min(64,total-start)
            uniform = rng.random((block,n))
            selected = np.argpartition(uniform,k-1,axis=1)[:,:k]
            rows[offset+start:offset+start+block,:k] = np.sort(selected,axis=1)
        offset += total
    return orders,rows,schedule


def draw_tail(n, b, cutoff, samples, batches, seed):
    """Importance-sample the remaining expansion orders with full support."""
    rng = np.random.default_rng(np.random.SeedSequence([seed,1]))
    degrees = np.arange(cutoff+1,n+1)
    # A geometric proposal puts most draws near the truncation boundary.
    probabilities = .62**np.arange(len(degrees),dtype=float)
    probabilities /= sum(probabilities)
    chosen = rng.choice(degrees,size=(batches,samples),p=probabilities).ravel()
    orders = np.column_stack((chosen,np.repeat(np.arange(batches),samples),
                 [comb(n,int(k))*b**int(k)/(samples*probabilities[k-cutoff-1])
                  for k in chosen]))
    subsets = np.zeros((len(chosen),int(max(chosen))),dtype=np.int32)
    for i,k in enumerate(chosen):
        subsets[i,:k] = np.sort(rng.choice(n,size=k,replace=False))
    return orders,subsets



def phase_lu(factor):
    lu, permutation = factor
    diag = np.diag(lu)
    if np.min(np.abs(diag)) < 1e-12:
        raise ValueError("singular Gaussian overlap")
    signs = np.count_nonzero(permutation != np.arange(len(diag)))
    return (-1.)**signs * np.prod(diag/abs(diag))


def coefficient_tail(weights, cutoff):
    coeff = np.zeros(len(weights)+1)
    coeff[0] = 1.
    for j,w in enumerate(weights):
        coeff[1:j+2] += w*coeff[:j+1]
    return sum(coeff[cutoff+1:])


@njit(nogil=True, cache=True)
def skew_row_norms(wick):
    """Row norms of triu(wick, 1) minus its transpose, without dense copies."""
    squared = np.zeros(len(wick))
    for i in range(len(wick)):
        for j in range(i+1,len(wick)):
            value = wick[i,j]
            magnitude = value.real**2+value.imag**2
            squared[i] += magnitude
            squared[j] += magnitude
    return np.sqrt(squared)


def overlap_lu(adjoint, first):
    # Transpose into LAPACK's column-major order before the matrix multiply.
    # This leaves the result Fortran-contiguous for in-place LU factorization.
    matrix = (first.T@adjoint.T).T
    return lu_factor(matrix,overwrite_a=True,check_finite=False)


def gaussian_link(first, second, n, g):
    cols = np.arange(n)
    order = np.column_stack((2*n+2*cols, 2*cols, 2*cols+1, 2*n+2*cols+1)).ravel()
    swap = (order+2*n)%(4*n)
    filter_squared = np.ones(4*n)
    filter_squared[0:2*n:2] = np.exp(2*g)
    filter_squared[2*n::2] = np.exp(-2*g)
    adjoint = second.conj().T
    free_phase_squared = phase_lu(overlap_lu(adjoint,first))
    filtered_lu = overlap_lu(adjoint*filter_squared,first)
    gaussian_correction = np.angle(phase_lu(filtered_lu)/free_phase_squared)/2
    if abs(gaussian_correction) > .25:
        raise ValueError("one-body filter phase increment is too large")
    filter_weights = np.sqrt(filter_squared)
    wick = (first[order]*filter_weights[order,None]) @ lu_solve(
        filtered_lu,adjoint[:,swap]*filter_weights[None,swap],check_finite=False)
    return free_phase_squared,gaussian_correction,wick


@njit(nogil=True, cache=True)
def expand_stripe_wick(kernel, twist_phases, axis):
    """Expand the translational kernel into the upper Wick triangle."""
    size = len(kernel)
    wick = np.empty((4*size**2,4*size**2),np.complex128)
    for i in range(len(wick)):
        x_i,y_i = (i//4)%size,(i//4)//size
        along_i,across_i = (x_i,y_i) if axis == 0 else (y_i,x_i)
        for j in range(i+1,len(wick)):
            x_j,y_j = (j//4)%size,(j//4)//size
            along_j,across_j = (x_j,y_j) if axis == 0 else (y_j,x_j)
            displacement = across_i-across_j
            wick[i,j] = (kernel[displacement%size,4*along_i+i%4,4*along_j+j%4]
                         *twist_phases[displacement+size-1])
    return wick


def stripe_link(first, second, axis, transverse, g):
    size = len(first)
    local_order = np.arange(4*size).reshape(size,4)
    nambu = np.r_[local_order[:,:2].ravel(),local_order[:,2:].ravel()]
    blocks = [gaussian_link(a[nambu],b[nambu],size,g) for a,b in zip(first,second)]
    phase = np.prod([block[0] for block in blocks])
    correction = fsum(block[1] for block in blocks)
    # The momentum blocks are ordered at k=(2*pi*j+transverse)/L.
    kernel = np.fft.ifft(np.array([block[2] for block in blocks]),axis=0)
    displacements = np.arange(1-size,size)
    twists = np.exp(1j*transverse*displacements/size)
    return phase,correction,expand_stripe_wick(kernel,twists,axis)


def process_link(gaussian, b, orders, subsets, batches, max_order, sampled_tail=None):
    free_phase_squared,gaussian_correction,wick = gaussian
    n = len(wick)//4
    local,pairs = exact_pairs(wick)
    one = 1+b*local
    inverse = 1/one
    control = np.prod(one)*(1+b**2*np.einsum("ij,i,j->",pairs,inverse,inverse))
    corrections = sample_residuals(wick,local,pairs,orders,subsets,batches)
    if sampled_tail is not None:
        corrections += sample_residuals(wick,local,pairs,*sampled_tail,batches)
        # All residual orders are represented in the stochastic estimator.
        return free_phase_squared,gaussian_correction,control,corrections,0.

    # Hadamard on the skew contraction submatrix bounds each exact subset Pfaffian.
    row_norm = skew_row_norms(wick)
    row_bound = np.sqrt(np.prod(row_norm.reshape(-1,4),axis=1))
    exact_tail = coefficient_tail(b*row_bound,max_order)
    max_local = b*max(abs(local))
    independent_tail = sum(comb(n,k)*max_local**k for k in range(max_order+1,n+1))
    pair_tail = b**2*np.sum(abs(pairs))*sum(comb(n-2,k)*max_local**k
                                               for k in range(max_order-1,n-1))
    return free_phase_squared,gaussian_correction,control,corrections,exact_tail+independent_tail+pair_tail


def run(size, steps, cache_steps, directory, g, max_order, samples, batches, seed, workers,
        phase_branch=None, tail_samples=0):
    manifest = directory/"model.json"
    model = json.loads(manifest.read_text()) if manifest.exists() else {"shape": "both_jagged"}
    if (model.get("size",size),model.get("steps",cache_steps)) != (size,cache_steps):
        raise ValueError("Size or grid does not match the cached model.")
    edges,(c,r) = path_graph(steps)
    factor = cache_steps//steps
    if steps*factor != cache_steps:
        raise ValueError("cache grid must be divisible by the requested grid")
    b = np.expm1(2*g)
    orders,subsets,schedule = draw_subsets(size**2,b,max_order,samples,batches,seed)
    sampled_tail = None
    if tail_samples and max_order < size**2:
        sampled_tail = draw_tail(size**2,b,max_order,tail_samples,batches,seed)
    if model["shape"] == "straight":
        from complex_hopping_braiding import expand_positive_stripes, stripe_geometry

    def evaluate(edge):
        angles = np.asarray(edge)*4*np.pi/steps
        first,second = (np.load(directory/f"{factor*x}_{factor*y}.npy") for x,y in edge)
        if first.ndim == second.ndim == 3:
            axis_a,_,transverse_a = stripe_geometry(*angles[0])
            axis_b,_,transverse_b = stripe_geometry(*angles[1])
            if axis_a == axis_b and transverse_a == transverse_b:
                gaussian = stripe_link(first,second,axis_a,transverse_a,g)
                return process_link(gaussian,b,orders,subsets,batches,max_order,sampled_tail)
        # When a leg switches Fourier basis at a corner, use the common
        # real-space basis so the free determinant phases still sew exactly.
        if first.ndim == 3:
            first = expand_positive_stripes(first,*angles[0])
        if second.ndim == 3:
            second = expand_positive_stripes(second,*angles[1])
        gaussian = gaussian_link(first,second,size**2,g)
        return process_link(gaussian,b,orders,subsets,batches,max_order,sampled_tail)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = []
        for i,row in enumerate(pool.map(evaluate,edges),1):
            rows.append(row)
            if i%30==0:
                print(f"{steps} links/cycle: evaluated {i}/{len(edges)} distinct overlaps",flush=True)
    double_phase, gaussian, control, correction, tail = (
        np.array(values) for values in zip(*rows))
    # Lift the free doubled phases near the signed small-size reference.
    # For complex hopping this lift is independently checked against the BdG scan.
    free_c_r = summarize(double_phase,c,r)[:2]/2
    branch = np.array([-.5,0.] if phase_branch is None else phase_branch)
    free_c_r += np.rint(branch-free_c_r)
    link_phase = np.exp(1j*gaussian)
    totals = correction.sum(axis=1)
    overlap = control+totals/batches
    leave_one = control[None,:]+(totals[:,None]-correction).T/(batches-1)
    shift = summarize(link_phase*overlap,c,r)
    replicates = summarize(link_phase*leave_one,c,r)
    deviations = np.angle(np.exp(1j*np.pi*(replicates-shift)))/np.pi
    error = np.sqrt((batches-1)*np.mean((deviations-deviations.mean(axis=0))**2,axis=0))
    free = np.r_[free_c_r,free_c_r[0]-free_c_r[1]]
    phases = free+shift
    if phase_branch is None:
        phases = np.angle(np.exp(1j*np.pi*phases))/np.pi
    angles = np.arcsin(np.minimum(1,tail/abs(overlap)))/np.pi
    bounds = [sum(angles[c]),sum(angles[r]),
              sum(angles[np.setxor1d(c,r)])]
    points = {point for edge in edges for point in edge}
    gap = min(float((directory/f"{factor*x}_{factor*y}.txt").read_text()) for x,y in points)
    return dict(L=size,steps=steps,m=-2.,g=g,shape=model["shape"],
                alpha=model.get("alpha",[0.,0.]),seed=seed,
                disorder_width=model.get("disorder_width",0.),
                disorder_seed=model.get("disorder_seed"),
                batches=batches,samples_per_batch_by_order=schedule,max_order=max_order,
                tail_samples_per_batch=tail_samples if sampled_tail is not None else 0,
                estimator="positive-subset MC with exact one- and two-site control variates",
                free=free.tolist(),projected=phases.tolist(),mc_standard_error=error.tolist(),
                expansion_tail_bound=bounds,min_bdg_gap=gap,
                min_filter_correction_ratio=float(min(abs(overlap))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--size", type=int, default=20)
    prep.add_argument("--steps", type=int, default=160)
    prep.add_argument("--cache", type=Path, required=True)
    prep.add_argument("--workers", type=int, default=5)
    prep.add_argument("--complex-hopping", action="store_true",
                      help="use straight complex-hopping cuts and a momentum-block cache")
    prep.add_argument("--disorder-width",type=float,default=0.,help="onsite disorder uniform in [-W/2,W/2]")
    prep.add_argument("--disorder-seed",type=int,default=971)
    calc = sub.add_parser("run")
    calc.add_argument("--size", type=int, default=12)
    calc.add_argument("--steps", type=int, nargs="+", default=[80,160])
    calc.add_argument("--cache-steps", type=int, default=160)
    calc.add_argument("--cache", type=Path, required=True)
    calc.add_argument("--output", type=Path, required=True)
    calc.add_argument("--workers", type=int, default=5)
    calc.add_argument("--g", type=float, default=.02)
    calc.add_argument("--max-order", type=int, default=23)
    calc.add_argument("--samples", type=int, default=512)
    calc.add_argument("--batches", type=int, default=16)
    calc.add_argument("--seed", type=int, default=971)
    calc.add_argument("--tail-samples",type=int,default=0,
                      help="importance samples per batch for orders above --max-order")
    calc.add_argument("--phase-branch", type=float, nargs=2, metavar=("C_OVER_PI","R_OVER_PI"),
                      help="signed free-phase anchors for the unwrapped branch")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.size,args.steps,args.cache,args.workers,args.complex_hopping,
                args.disorder_width,args.disorder_seed)
    else:
        with args.output.open("x") as output:
            for steps in args.steps:
                row = run(args.size,steps,args.cache_steps,args.cache,args.g,args.max_order,
                          args.samples,args.batches,args.seed,args.workers,args.phase_branch,args.tail_samples)
                line = json.dumps(row)
                print(line,flush=True)
                output.write(line+"\n")
                output.flush()


if __name__ == "__main__":
    main()
