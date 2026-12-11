"""Monte Carlo for double-occupancy suppression on clean or disordered tori.

Partition the squared filter by the pattern S of occupied c orbitals.
On cells in S, a d vacancy keeps unit weight and an occupied d orbital
keeps weight (1-g_paper)**2. At the endpoint only d vacancies remain.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np
from numba import njit
from scipy.linalg import lu_factor, lu_solve

from complex_hopping_braiding import expand_positive_stripes
from gutzwiller_large import overlap_lu, path_graph, pfaffian_elimination, phase_lu, summarize


def samples_by_occupation(n, samples, batches, seed):
    rng = np.random.default_rng(seed)
    exact, masks, weights, groups = [],[],[],[]
    powers = np.left_shift(np.uint64(1),np.arange(n,dtype=np.uint64))
    middle = max(8,int(np.ceil(.27*n)))
    for k in range(n+1):
        choices = comb(n,k)
        if choices <= 120:
            exact.extend(sum(1 << i for i in sites) for sites in combinations(range(n),k))
            continue
        count = samples if 3 <= k <= middle else max(2,samples//12)
        for batch in range(batches):
            uniform = rng.random((count,n))
            subset = np.argpartition(uniform,k-1,axis=1)[:,:k]
            masks.extend(np.bitwise_or.reduce(powers[subset],axis=1))
            weights.extend([choices/count]*count)
            groups.extend([batch]*count)
    return (np.asarray(exact,np.uint64)[:,None],np.asarray(masks,np.uint64)[:,None],
            np.asarray(weights,float),np.asarray(groups,np.int64))


@njit(nogil=True,cache=True)
def cell_occupied(bits, cell):
    return (bits[cell//64] & (np.uint64(1) << np.uint64(cell%64))) != 0


@njit(nogil=True,cache=True)
def occupancy_projector(wick, bits, indices, scratch):
    size = 0
    for cell in range(len(wick)//4):
        op = 4*cell
        if cell_occupied(bits,cell):
            indices[size] = op
            indices[size+1] = op+1
            indices[size+2] = op+2
            indices[size+3] = op+3
            size += 4
        else:
            indices[size] = op+1
            indices[size+1] = op
            size += 2
    for i in range(size):
        for j in range(i+1,size):
            element = wick[indices[i],indices[j]]
            scratch[i,j],scratch[j,i] = element,-element
    return pfaffian_elimination(scratch,size)


@njit(nogil=True,cache=True)
def link_estimates(wick, exact, masks, weights, groups, batches):
    scratch = np.zeros_like(wick)
    indices = np.empty(len(wick),np.int64)
    fixed = 0.+0j
    for bits in exact:
        fixed += occupancy_projector(wick,bits,indices,scratch)
    batch_sums = np.zeros(batches,np.complex128)
    for bits,weight,batch in zip(masks,weights,groups):
        batch_sums[batch] += weight*occupancy_projector(wick,bits,indices,scratch)
    return fixed,batch_sums


def reduce_c_vacuum(wick):
    """Factor out the all-c-empty Pfaffian and reduce each sampled minor."""
    cells = np.arange(len(wick)//4)
    c = np.column_stack((4*cells+1,4*cells)).ravel()
    d = np.column_stack((4*cells+2,4*cells+3)).ravel()
    aa = np.triu(wick[np.ix_(c,c)],1)
    aa = aa-aa.T
    bb = wick[np.ix_(c,d)]
    dd = np.triu(wick[np.ix_(d,d)],1)
    dd = dd-dd.T
    factor = pfaffian_elimination(aa.copy(),len(c))
    if abs(factor) < 1e-100:
        return None
    lu = lu_factor(aa,check_finite=False)
    inverse = lu_solve(lu,np.eye(len(c)),check_finite=False)
    if np.max(abs(inverse)) > 1e5:
        return None
    cross = inverse@bb
    combined = np.block([[inverse,cross],[-cross.T,dd+bb.T@cross]])
    reindex = np.column_stack((2*cells,2*cells+1,len(c)+2*cells,len(c)+2*cells+1)).ravel()
    compressed = combined[np.ix_(reindex,reindex)]
    compressed[4*cells,4*cells+1] += 1
    return factor,compressed


def soften_occupancy_wick(wick, remaining):
    """Replace the selected d-vacancy factors by (1-r)*(1-n_d)+r in place."""
    if remaining:
        operators = np.arange(len(wick))
        scale = np.where(operators%4>=2,np.sqrt(1-remaining),1.)
        vacancy = operators[2::4]
        # The additive term pairs the two adjacent d operators in Wick's rule.
        wick *= scale[:,None]
        wick *= scale[None,:]
        wick[vacancy,vacancy+1] += remaining
    return wick


@njit(nogil=True,cache=True)
def upper_pfaffian(matrix, size):
    """Pivot and eliminate the upper triangle of a skew-symmetric minor."""
    pf = 1.+0j
    for i in range(0,size,2):
        first = i+1
        pivot_index = first
        for j in range(first+1,size):
            if abs(matrix[i,j]) > abs(matrix[i,pivot_index]):
                pivot_index = j
        if matrix[i,pivot_index] == 0:
            return 0j
        if pivot_index != first:
            matrix[i,first],matrix[i,pivot_index] = matrix[i,pivot_index],matrix[i,first]
            matrix[first,pivot_index] = -matrix[first,pivot_index]
            for j in range(first+1,pivot_index):
                matrix[first,j],matrix[j,pivot_index] = -matrix[j,pivot_index],-matrix[first,j]
            for j in range(pivot_index+1,size):
                matrix[first,j],matrix[pivot_index,j] = matrix[pivot_index,j],matrix[first,j]
            pf = -pf
        pivot = matrix[i,first]
        pf *= pivot
        for j in range(first+1,size):
            left,right = matrix[first,j]/pivot,matrix[i,j]/pivot
            for k in range(j+1,size):
                matrix[j,k] += left*matrix[i,k]-right*matrix[first,k]
    return pf


@njit(nogil=True,cache=True)
def fill_upper_minor(wick, bits, indices, scratch):
    count = 0
    for cell in range(len(wick)//4):
        if cell_occupied(bits,cell):
            indices[count] = cell
            count += 1
    size = 4*count
    for i in range(size):
        row = 4*indices[i//4]+i%4
        for j in range(i+1,size):
            col = 4*indices[j//4]+j%4
            scratch[i,j] = wick[row,col]
    return count


@njit(nogil=True,cache=True)
def reduced_projector(wick, bits, indices, scratch):
    count = fill_upper_minor(wick,bits,indices,scratch)
    pf = upper_pfaffian(scratch,4*count)
    return pf if count%2 == 0 else -pf


@njit(nogil=True,cache=True)
def reduced_estimates(wick, exact, masks, weights, groups, batches):
    scratch = np.zeros_like(wick)
    indices = np.empty(len(wick)//4,np.int64)
    fixed = 0.+0j
    for bits in exact:
        fixed += reduced_projector(wick,bits,indices,scratch)
    totals = np.zeros(batches,np.complex128)
    for bits,weight,batch in zip(masks,weights,groups):
        totals[batch] += weight*reduced_projector(wick,bits,indices,scratch)
    return fixed,totals


@njit(nogil=True,cache=True)
def reduced_probability(wick, bits, indices, scratch):
    """Magnitude of the Pfaffian for the nonnegative diagonal weights."""
    size = 4*fill_upper_minor(wick,bits,indices,scratch)
    if size == 0:
        return 1.
    for i in range(size):
        scratch[i,i] = 0.
        for j in range(i+1,size):
            scratch[j,i] = -scratch[i,j]
    return np.exp(.5*np.linalg.slogdet(scratch[:size,:size])[1])


@njit(nogil=True,cache=True)
def corner_weight(bits, kernel, scale, compact, indices, scratch):
    if compact:
        return abs(scale)*reduced_probability(kernel,bits,indices,scratch)
    return max(0.,occupancy_projector(kernel,bits,indices,scratch).real)


@njit(nogil=True,cache=True)
def mixture_weight(bits, kernels, scales, compact, indices, scratch):
    total = 0.
    for i in range(len(kernels)):
        total += corner_weight(bits,kernels[i],scales[i],compact[i],indices,scratch)
    return total


@njit(nogil=True,cache=True)
def flip_cell(state, cell):
    state[cell//64] ^= np.uint64(1) << np.uint64(cell%64)


@njit(nogil=True,cache=True)
def cell_at_rank(state, cells, occupied, rank):
    for cell in range(cells):
        if cell_occupied(state,cell) == occupied:
            if rank == 0:
                return cell
            rank -= 1
    return -1


@njit(nogil=True,cache=True)
def balanced_move(state, cells, occupied, move, first_draw, second_draw):
    empty = cells-occupied
    if move < .35 and empty:
        site = cell_at_rank(state,cells,False,int(first_draw*empty))
        return site,-1,1,empty/(occupied+1)
    if .35 <= move < .70 and occupied:
        site = cell_at_rank(state,cells,True,int(first_draw*occupied))
        return site,-1,-1,occupied/(empty+1)
    if move >= .70 and occupied and empty:
        filled_site = cell_at_rank(state,cells,True,int(first_draw*occupied))
        empty_site = cell_at_rank(state,cells,False,int(second_draw*empty))
        return filled_site,empty_site,0,1.
    return -1,-1,0,1.


@njit(nogil=True,cache=True)
def markov_chain(kernels, scales, compact, first_sites, second_sites,
                 uniforms, burn, thin, output, weights, moves, balanced,
                 corner_draws, corner_uniforms):
    scratch = np.zeros_like(kernels[0])
    indices = np.empty(len(scratch),np.int64)
    state = np.zeros(output.shape[1],np.uint64)
    auxiliary = len(corner_draws) > 0
    corner = 0
    if auxiliary:
        weight = corner_weight(state,kernels[corner],scales[corner],compact[corner],indices,scratch)
    else:
        weight = mixture_weight(state,kernels,scales,compact,indices,scratch)
    accepted = 0
    count = 0
    occupied = 0
    cells = len(scratch)//4
    for i in range(len(first_sites)):
        if balanced:
            first,second,delta,hastings = balanced_move(
                state,cells,occupied,moves[i],first_sites[i],second_sites[i])
        else:
            first,second = int(first_sites[i]),int(second_sites[i])
            delta,hastings = 0,1.
        if first >= 0:
            flip_cell(state,first)
            if second >= 0:
                flip_cell(state,second)
            if auxiliary:
                candidate_weight = corner_weight(
                    state,kernels[corner],scales[corner],compact[corner],indices,scratch)
            else:
                candidate_weight = mixture_weight(state,kernels,scales,compact,indices,scratch)
            if candidate_weight > 0 and uniforms[i]*weight < candidate_weight*hastings:
                weight = candidate_weight
                occupied += delta
                accepted += 1
            else:
                flip_cell(state,first)
                if second >= 0:
                    flip_cell(state,second)
        if auxiliary and i%4 == 0:
            trial = corner_draws[i//4]
            if trial != corner:
                trial_weight = corner_weight(
                    state,kernels[trial],scales[trial],compact[trial],indices,scratch)
                if corner_uniforms[i//4]*weight < trial_weight:
                    corner,weight = trial,trial_weight
        if i >= burn and (i-burn)%thin == 0:
            if weight <= 0:
                raise ValueError("No nonzero projected reference weight")
            output[count,:] = state
            if auxiliary:
                marginal = weight
                for j in range(len(kernels)):
                    if j != corner:
                        marginal += corner_weight(
                            state,kernels[j],scales[j],compact[j],indices,scratch)
                weights[count] = 1./marginal
            else:
                weights[count] = 1./weight
            count += 1
    return accepted/len(first_sites)


def occupation_chains(wicks, samples, batches, seed, workers, burn=None, balanced=False,
                      auxiliary=False,reference_count=None):
    """Sample a diagonal mixture of the four corner projected states.

    With an auxiliary corner, the joint target is the diagonal weight for
    the selected corner. The occupation marginal is the sum of those weights,
    which is still evaluated for every retained draw.
    """
    count = len(wicks) if reference_count is None else reference_count
    scales = np.ones(count,np.complex128)
    compact = np.zeros(count,bool)
    for i,wick in enumerate(wicks):
        if i==0:
            kernels = np.empty((count,*wick.shape),wick.dtype)
        model = reduce_c_vacuum(wick)
        if model is None:
            kernels[i] = wick
        else:
            scales[i],kernels[i] = model
            compact[i] = True
        del wick,model
    n = kernels.shape[1]//4
    burn = max(1200,16*n) if burn is None else burn
    thin = 8
    length = burn+thin*samples
    rng = np.random.default_rng(seed)
    shape = (batches,length)
    if balanced:
        first_sites = rng.random(shape)
        second_sites = rng.random(shape)
        moves = rng.random(shape)
    else:
        first_sites = rng.integers(n,size=shape)
        second_sites = rng.integers(n,size=shape)
        second_sites[rng.random(shape)>=.32] = -1
        moves = np.empty((batches,0))
    uniforms = rng.random(shape)
    corner_shape = (batches,(length+3)//4 if auxiliary else 0)
    corner_draws = rng.integers(len(kernels),size=corner_shape)
    corner_uniforms = rng.random(corner_shape)
    words = (n+63)//64
    masks = np.empty((batches,samples,words),np.uint64)
    weights = np.empty((batches,samples))

    def solve(batch):
        return markov_chain(kernels,scales,compact,first_sites[batch],second_sites[batch],uniforms[batch],
                            burn,thin,masks[batch],weights[batch],moves[batch],balanced,
                            corner_draws[batch],corner_uniforms[batch])

    first = solve(0)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        acceptance = [first,*pool.map(solve,range(1,batches))]
    return masks,weights,acceptance,burn,thin


def importance_samples(wicks, samples, batches, seed, workers, blocks=1, burn=None,
                       balanced=False, auxiliary=False,reference_count=None):
    masks,weights,acceptance,burn,thin = occupation_chains(
        wicks,samples,batches,seed,workers,burn,balanced,auxiliary,reference_count)
    words = masks.shape[-1]
    block_size = samples//blocks
    groups = np.repeat(np.arange(batches*blocks),block_size)
    unique_masks = []
    unique_weights = []
    unique_groups = []
    flat_masks = masks.reshape(-1,words)
    flat_weights = weights.ravel()/block_size
    for group in range(batches*blocks):
        selection = slice(group*block_size,(group+1)*block_size)
        unique,inverse = np.unique(flat_masks[selection],axis=0,return_inverse=True)
        unique_masks.append(unique)
        unique_weights.append(np.bincount(inverse,weights=flat_weights[selection]))
        unique_groups.append(np.full(len(unique),group))
    sample_data = (np.empty((0,words),np.uint64),np.concatenate(unique_masks),
                   np.concatenate(unique_weights),np.concatenate(unique_groups))
    diagnostics = None
    if blocks > 1:
        counts = np.unpackbits(masks.view(np.uint8),axis=-1).sum(axis=-1)
        diagnostics = dict(burn=burn,thin=thin,distinct_mask_evaluations=len(sample_data[1]),
                           mean_occupied_c=counts.mean(axis=1).tolist(),
                           split_rhat_occupied_c=split_rhat(counts),
                           split_rhat_log_weight=split_rhat(np.log(weights)))
    return sample_data,acceptance,diagnostics


def split_rhat(draws):
    """Split-chain variance diagnostic for a scalar time series."""
    split = draws.reshape(-1,draws.shape[1]//2)
    within = split.var(axis=1,ddof=1).mean()
    between = split.mean(axis=1).var(ddof=1)
    if within == 0:
        return None
    return float(np.sqrt(1-1/split.shape[1]+between/within))


def estimate_phase(free, fixed, estimates, c, r):
    batches = estimates.shape[1]
    total = estimates.sum(axis=1)
    links = fixed+total/batches
    leave_one = fixed[None,:]+(total[:,None]-estimates).T/(batches-1)
    shift = summarize(links,c,r)
    replicates = summarize(leave_one,c,r)
    differences = np.angle(np.exp(1j*np.pi*(replicates-shift)))/np.pi
    error = np.sqrt((batches-1)*np.mean((differences-differences.mean(axis=0))**2,axis=0))
    return dict(projected=(free+shift).tolist(),mc_standard_error=error.tolist(),
                min_overlap_ratio=float(min(abs(links))))


def add_twist_quadrants(edges, steps):
    """Return a clockwise link incidence array indexed by quadrant and axis."""
    half = steps//4
    period = 2*half
    index = {edge:i for i,edge in enumerate(edges)}
    terms = []
    for x,y in ((0,0),(half,0),(0,half),(half,half)):
        axes = [[],[]]
        for axis in (0,1):
            for step in range(half):
                for side in (0,1):
                    point = [x,y]
                    point[axis] += step
                    point[1-axis] += side*half
                    end = point.copy()
                    end[axis] += 1
                    edge = tuple(coord%period for coord in point),tuple(coord%period for coord in end)
                    if edge not in index:
                        index[edge] = len(edges)
                        edges.append(edge)
                    axes[axis].append((index[edge],(2*side-1)*(1-2*axis)))
        terms.append(axes)
    weights = np.zeros((4,2,len(edges)))
    for quadrant,axes in enumerate(terms):
        for axis,terms_on_axis in enumerate(axes):
            for link,sign in terms_on_axis:
                weights[quadrant,axis,link] += sign
    return weights


def quadrant_response(fixed, estimates, weights):
    """Resolve the change relative to g=0 using common samples in both legs."""
    batches = estimates.shape[1]
    total = estimates.sum(axis=1)
    phase = np.angle(fixed+total/batches)/np.pi
    leave_out = np.angle(fixed[None,:]+(total[:,None]-estimates).T/(batches-1))/np.pi
    basis = np.concatenate((weights,weights.sum(axis=1,keepdims=True)),axis=1)
    combined = basis@phase
    fluctuations = np.einsum("qke,be->bqk",basis,leave_out-phase)
    errors = np.sqrt((batches-1)*fluctuations.var(axis=0))
    return combined.tolist(),errors.tolist(),phase.tolist()


def compute(cache, steps, samples, batches, seed, workers, phase_branch=(-.5,0.),
            sampler="stratified", blocks=1, burn=None, balanced=False, auxiliary=False,
            g_paper=1., quadrants=False):
    if not 0 <= g_paper <= 1:
        raise ValueError("Gutzwiller g must be between zero and one.")
    if batches < 2 or blocks < 1 or samples < blocks or samples%blocks:
        raise ValueError("Require at least two chains and equal-sized sample blocks.")
    if sampler != "mixture" and (blocks > 1 or balanced or auxiliary or burn is not None):
        raise ValueError("Convergence blocks and chain options require the mixture sampler.")
    if blocks > 1 and (samples < 4 or samples%2):
        raise ValueError("Split-chain diagnostics require an even chain length of at least four.")
    if burn is not None and burn < 0:
        raise ValueError("Burn-in cannot be negative.")
    model = json.loads((cache/"model.json").read_text())
    size = model["size"]
    dimensions = model.get("dimensions",[size,size])
    area = dimensions[0]*dimensions[1]
    cached_steps = model["steps"]
    stride = cached_steps//steps
    if stride*steps != cached_steps:
        raise ValueError("Expected a Gaussian cache on a compatible twist mesh.")
    edges,(c,r) = path_graph(steps)
    weights = add_twist_quadrants(edges,steps) if quadrants else None
    n = 2*area
    cells = np.arange(0,n,2)
    order = np.column_stack((n+cells,cells,cells+1,n+cells+1)).ravel()
    swap = (order+n)%(2*n)
    remaining = (1-g_paper)**2

    def frame(x,y):
        data = np.load(cache/f"{stride*x}_{stride*y}.npy")
        if data.ndim == 3:
            if dimensions[0]!=dimensions[1]:
                raise ValueError("Rectangular Gaussian caches must use real-space frames.")
            return expand_positive_stripes(data,4*np.pi*x/steps,4*np.pi*y/steps)
        return data

    def transition(first,second):
        adjoint = second.conj().T
        lu = overlap_lu(adjoint,first)
        wick = first[order]@lu_solve(lu,adjoint[:,swap],check_finite=False)
        return phase_lu(lu),soften_occupancy_wick(wick,remaining)

    acceptance = diagnostics = None
    if sampler == "mixture":
        corner = steps//4

        def corner_wicks():
            for x,y in ((0,0),(corner,0),(0,corner),(corner,corner)):
                state = frame(x,y)
                yield transition(state,state)[1]
                del state

        sampleset,acceptance,diagnostics = importance_samples(
            corner_wicks(),samples,batches,seed,workers,blocks,burn,balanced,auxiliary,
            reference_count=4)
    elif sampler == "stratified":
        if area > 64:
            raise ValueError("Use the mixture sampler above 64 cells.")
        sampleset = samples_by_occupation(area,samples,batches,seed)
    else:
        raise ValueError(f"Unknown sampler: {sampler}")

    def evaluate(edge):
        phase,wick = transition(*(frame(*point) for point in edge))
        reduced = reduce_c_vacuum(wick)
        if reduced is None:
            fixed,estimates = link_estimates(wick,*sampleset,batches*blocks)
        else:
            factor,kernel = reduced
            fixed,estimates = reduced_estimates(kernel,*sampleset,batches*blocks)
            fixed *= factor
            estimates *= factor
        return phase,fixed,estimates

    # Compile before starting the workers.
    first = evaluate(edges[0])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = [first,*pool.map(evaluate,edges[1:])]
    free_links,fixed,estimates = (np.array(values) for values in zip(*rows))
    free_pair = summarize(free_links,c,r)[:2]/2
    free_pair += np.rint(np.asarray(phase_branch)-free_pair)
    free = np.r_[free_pair,free_pair[0]-free_pair[1]]
    by_block = estimates.reshape(len(edges),batches,blocks)
    result = dict(L=size,dimensions=dimensions,steps=steps,alpha=model["alpha"],
                disorder_width=model.get("disorder_width",0.),
                disorder_seed=model.get("disorder_seed"),
                g_paper=g_paper,gamma=None if g_paper==1. else float(-np.log1p(-g_paper)),
                seed=seed,batches=batches,samples_per_stratum=samples,
                estimator=f"{sampler} MC of fixed-c occupation projectors",chain_acceptance=acceptance,
                reference_sampling="joint corner and occupations" if auxiliary else "marginal",
                proposal="birth/death/swap" if balanced else "uniform site flips",
                free=free.tolist(),**estimate_phase(free,fixed,by_block.mean(axis=2),c,r))
    if weights is not None:
        corrections,errors,link_phase = quadrant_response(fixed,by_block.mean(axis=2),weights)
        result["twist_quadrants"] = dict(
            origins_over_pi=[[0,0],[1,0],[0,1],[1,1]],columns=["x","y","sum"],
            correction_over_pi=corrections,mc_standard_error=errors,
            edges=np.asarray(edges).tolist(),link_correction_over_pi=link_phase)
    if diagnostics is not None:
        points = []
        for count in range(1,blocks+1):
            estimate = estimate_phase(free,fixed,by_block[:,:,:count].mean(axis=2),c,r)
            points.append(dict(samples_per_chain=count*samples//blocks,**estimate))
        diagnostics.update(checkpoints=points,blocks=[
            estimate_phase(free,fixed,by_block[:,:,i],c,r) for i in range(blocks)])
        result["convergence"] = diagnostics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=64)
    parser.add_argument("--samples",type=int,default=96)
    parser.add_argument("--batches",type=int,default=8)
    parser.add_argument("--seed",type=int,default=131)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--sampler",choices=("stratified","mixture"),default="stratified")
    parser.add_argument("--blocks",type=int,default=1)
    parser.add_argument("--burn",type=int)
    parser.add_argument("--balanced",action="store_true",help="Propose births, deaths and swaps")
    parser.add_argument("--g-paper",type=float,default=1.)
    parser.add_argument("--auxiliary-corner",action="store_true",
                        help="Sample one auxiliary corner between retained draws")
    parser.add_argument("--phase-branch",type=float,nargs=2,default=(-.5,0.),
                        metavar=("C_OVER_PI","R_OVER_PI"))
    args = parser.parse_args()
    row = compute(args.cache,args.steps,args.samples,args.batches,args.seed,args.workers,
                  phase_branch=args.phase_branch,sampler=args.sampler,blocks=args.blocks,
                  burn=args.burn,balanced=args.balanced,auxiliary=args.auxiliary_corner,
                  g_paper=args.g_paper)
    with args.output.open("x") as handle:
        handle.write(json.dumps(row)+"\n")
    print(json.dumps(row),flush=True)


if __name__ == "__main__":
    main()
