"""Full Fock-space test. Run with Python 3 and NumPy; phases use i<psi|dpsi>."""
import csv
from pathlib import Path
import numpy as np

# Protocol vertices in units of pi.
C = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 2)]
R = [(0, 0), (2, 0), (2, 2)]


def annihilation(site, sites):
    op = np.zeros((2**sites, 2**sites))
    for state in range(2**sites):
        if state & (1 << site):
            lower = state & ((1 << site) - 1)
            op[state ^ (1 << site), state] = (-1)**lower.bit_count()
    return op


def smooth(x):
    # Quintic step with zero first and second derivatives at both joins.
    x = np.clip(x, 0, 1)
    return x**3 * (10 - 15*x + 6*x*x)


def cycle(sites, hopping, rho, path, steps):
    c = [annihilation(j, sites) for j in range(sites)]
    static = sum(op.T @ op for op in c) - np.eye(2**sites)
    if sites > 2:
        for j in range(sites):
            link = c[j].T @ c[(j+1) % sites]
            static -= hopping * (link + link.T)
    create_pair = c[0].T @ c[1].T
    states = []
    gap = np.inf
    for a, b in zip(path, path[1:]):
        for t in np.arange(steps)/steps:
            x, y = np.array(a) + t*(np.array(b)-a)
            u = x - 1
            radius = rho*smooth(3*u)*smooth(3*(1-u)) * np.sin(np.pi*y/2)**2
            delta = radius * np.exp(2j*np.pi*smooth(3*u-1))
            h = static + delta*create_pair + delta.conjugate()*create_pair.T
            energies, vectors = np.linalg.eigh(h)
            states.append(vectors[:, 0])
            gap = min(gap, energies[1]-energies[0])
    v = np.array(states)
    overlaps = np.sum(v.conj()*np.roll(v, -1, axis=0), axis=1)
    assert np.min(np.abs(overlaps)) > .99
    return -np.angle(np.prod(overlaps/np.abs(overlaps)))/np.pi, gap


def main():
    rows = []
    for sites, hopping in [(2, 0), (4, .35)]:
        for rho in [0, 1, np.sqrt(3), 3]:
            for steps in [240, 480, 960, 1920]:
                gc, dc = cycle(sites, hopping, rho, C, steps)
                gr, dr = cycle(sites, hopping, rho, R, steps)
                value = np.angle(np.exp(1j*np.pi*(gc-gr)))/np.pi
                rows.append((sites, hopping, rho, steps, gc, gr, value, min(dc, dr)))
                if steps == 1920:
                    if sites == 2:
                        assert abs(value + 1 - 1/np.sqrt(1+rho**2)) < 2e-5
                    print(sites, rho, value, min(dc, dr))
    with Path(__file__).with_name('results.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['sites','hopping','rho','steps_per_leg','gamma_C_over_pi',
                         'gamma_R_over_pi','relative_over_pi','min_sampled_gap'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
