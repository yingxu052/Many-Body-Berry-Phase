"""Independent bulk and many-body calculation for the complete Fig. 2 grid.

Run: python recompute_fig2_500x100.py
Requires Python 3.9+, NumPy and SciPy. Writes fig2_phase_diagram_500x100.csv
next to this file. mu is the mass m in Eqs. (9-11); t=t1=1, Delta_p=Delta,
Delta_s=Delta/2. The Bloch Hamiltonian fixes all zero-twist real-space
bonds. Forward seam hopping carries exp(+i Phi), seam pairing cos(Phi).

The 40 x 40 bulk calculation uses determinants of the two-band occupied
subspace on oriented momentum plaquettes (+x,+y,-x,-y). Independently,
40 forward ground-state overlaps on a 6 x 6 torus give theta = -arg(product)
for (0,0) -> (pi,0) -> (pi,pi) -> (2pi,pi) -> (2pi,2pi).
Paired-state overlaps use a common Thouless chart and pivoted Pfaffians.
At Delta=0 the overlap is the particle Slater determinant.

nu_M is the nearest integer to chern_raw. theta_BP_rad and theta_BP_over_pi
are unrounded. At a parity crossing both angles and min_link_overlap are NaN;
the continuous cycle gap there is zero by parity. For completed loops,
cycle_gap_over_t is the minimum *sampled* positive quasiparticle energy.
bulk_gap_mesh_over_t is the minimum positive BdG energy on the momentum mesh.
CSV rows are Delta-major, with mu varying fastest.
"""
import os

for k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
):
    os.environ[k] = "1"
import csv
import tempfile
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.linalg import eigh

X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0])
HOPS = [-Z + 1j * X, -Z + 1j * Y]
PAIRS = [1j * Z / 2, Z / 2]
L = 6
N = 2 * L * L
ROOT = Path(__file__).resolve().parent


def adj(a):
    return a.conj().swapaxes(-1, -2)


def bulk(m, d, n=40):
    k = 2 * np.pi * np.arange(n) / n
    x, y = np.meshgrid(k, k, indexing="ij")

    def block(a, b):
        return a[..., None, None] * b

    h = block(-2 * np.cos(x) - 2 * np.cos(y) - m, Z)
    w = block(-2 * np.sin(x), X) + block(-2 * np.sin(y), Y)
    p = block(-d * (np.sin(x) - 1j * np.sin(y)), Z) - 1j * d * Y / 2
    H = np.concatenate(
        (
            np.concatenate((h + w, p), axis=-1),
            np.concatenate((adj(p), -(h - w).conj()), axis=-1),
        ),
        axis=-2,
    )
    e, v = np.linalg.eigh(H)
    gap = np.min(e[..., 2])
    if gap < 1e-10:
        return np.nan, gap
    u = v[..., :2]
    # Some BLAS builds set transient IEEE flags inside batched slogdet.
    # Check the output explicitly for zero or non-finite determinant phases.
    with np.errstate(invalid="ignore", divide="ignore"):
        links = [np.linalg.slogdet(adj(u) @ np.roll(u, -1, axis=a))[0] for a in (0, 1)]
    if not np.allclose(np.abs(links), 1.0, rtol=0, atol=1e-12):
        raise ArithmeticError("Ill-defined bulk plaquette link")
    a, b = links
    return (
        np.angle(a * np.roll(b, -1, 0) * np.conj(np.roll(a, -1, 1) * b)).sum()
        / (2 * np.pi),
        gap,
    )


@lru_cache(None)
def templates(steps):
    mats = []
    legs = np.array([[0, 0], [1, 0], [1, 1], [2, 1], [2, 2]]) * np.pi
    for left, right in zip(legs, legs[1:]):
        for j in range(steps):
            phi = left + (right - left) * j / steps
            h = np.zeros((N, N), complex)
            p = np.kron(np.eye(L * L), -1j * Y / 2)
            for y in range(L):
                for x in range(L):
                    i = 2 * (x + L * y)
                    for a, (xx, yy) in enumerate([((x + 1) % L, y), (x, (y + 1) % L)]):
                        z = phi[a] if (x, y)[a] == L - 1 else 0
                        q = 2 * (xx + L * yy)
                        h[i : i + 2, q : q + 2] += np.exp(1j * z) * HOPS[a]
                        pair = np.cos(z) * PAIRS[a]
                        p[i : i + 2, q : q + 2] += pair
                        p[q : q + 2, i : i + 2] -= pair.T
            mats.append((h + adj(h), p))
    return mats


# A common Slater reference with one occupied orbital per cell. A fixed
# site-dependent rotation avoids symmetry-forced zeros of the Thouless chart.
rng = np.random.default_rng(2411)
rot = np.zeros((N, N), complex)
for i in range(0, N, 2):
    a, b = rng.normal(size=2) + 1j * rng.normal(size=2)
    rot[i : i + 2, i : i + 2] = np.array(
        [[a, b], [-b.conjugate(), a.conjugate()]]
    ) / np.hypot(abs(a), abs(b))


def pf_phase(a):
    """Pivoted skew elimination; only the phase of the Pfaffian is needed."""
    a = a.copy()
    phase = 1.0
    for k in range(0, len(a) - 1, 2):
        i = k + 1 + np.argmax(abs(a[k, k + 1 :]))
        if i != k + 1:
            a[[k + 1, i], :] = a[[i, k + 1], :]
            a[:, [k + 1, i]] = a[:, [i, k + 1]]
            phase = -phase
        val = a[k, k + 1]
        if abs(val) < 1e-13:
            raise ArithmeticError("singular overlap")
        phase *= val / abs(val)
        u = a[k, k + 2 :]
        v = a[k + 1, k + 2 :]
        w = np.outer(v, u) / val
        a[k + 2 :, k + 2 :] += w - w.T
    return phase


def berry(m, d, steps=10):
    charts = []
    occupied = []
    gap = np.inf
    if d:
        parities = []
        for h, p in templates(steps)[::steps]:
            h = h - m * np.kron(np.eye(L * L), Z)
            e, v = eigh(np.block([[h, d * p], [d * adj(p), -h.conj()]]), driver="evd")
            if e[N] < 1e-9:
                return np.nan, 0.0, 0.0
            u, vh = v[:N, N:], v[N:, N:]
            parity = np.linalg.slogdet(np.block([[u, vh.conj()], [vh, u.conj()]]))[0]
            parities.append(round(parity.real))
        if len(set(parities)) > 1:
            return np.nan, 0.0, 0.0
        if parities[0] != 1:
            raise ArithmeticError("Odd parity throughout requires another chart")
    for j, (h, p) in enumerate(templates(steps)):
        h = h - m * np.kron(np.eye(L * L), Z)
        if d == 0:
            e, v = eigh(h, driver="evd")
            gap = min(gap, min(abs(e)))
            if gap < 1e-9:
                return np.nan, gap, 0.0
            occupied.append(v[:, e < 0])
            continue
        H = np.block([[h, d * p], [d * adj(p), -h.conj()]])
        e, v = eigh(H, driver="evd")
        gap = min(gap, e[N])
        if gap < 1e-9:
            return np.nan, gap, 0.0
        u = adj(rot) @ v[:N, N:]
        w = rot.T @ v[N:, N:]
        u[1::2], w[1::2] = w[1::2].copy(), u[1::2].copy()
        # Odd states have exactly singular U against the even reference.
        if j % steps == 0 and np.linalg.svd(u, compute_uv=False)[-1] < 1e-10:
            raise ArithmeticError("Singular even reference chart")
        z = -np.linalg.solve(adj(u), adj(w))
        charts.append((z - z.T) / 2)
        occupied.append(v[:, :N])
    product = 1.0
    minlink = 1.0
    for j, v in enumerate(occupied):
        q = (j + 1) % len(occupied)
        sign, logabs = np.linalg.slogdet(adj(v) @ occupied[q])
        minlink = min(minlink, np.exp(logabs / (2 if d else 1)))
        if d:
            eye = np.eye(N)
            sign = pf_phase(np.block([[charts[q], -eye], [eye, -charts[j].conj()]]))
        product *= sign
    return -np.angle(product) / np.pi, gap, minlink


def point(pair):
    m, d = pair
    c, g = bulk(m, d)
    theta, gap, link = berry(m, d)
    return m, d, c, g, theta, gap, link


FIELDS = [
    "mu",
    "Delta",
    "nu_M",
    "theta_BP_rad",
    "theta_BP_over_pi",
    "status",
    "chern_raw",
    "bulk_gap_mesh_over_t",
    "cycle_gap_over_t",
    "min_link_overlap",
]


def csv_row(result):
    mu, delta, chern, bulk_gap, theta, cycle_gap, link = result
    if np.isfinite(chern):
        index = round(chern)
        if abs(index - chern) > 1e-7:
            raise ArithmeticError(f"Nonintegral Chern number at {mu}, {delta}")
    else:
        index = np.nan
    if np.isfinite(theta):
        status = "gapped"
        if link <= 0:
            raise ArithmeticError(f"Zero overlap at {mu}, {delta}")
    else:
        status = "bulk_gap_closing" if not np.isfinite(chern) else "cycle_crossing"
        link = np.nan
    return (
        mu,
        delta,
        index,
        np.pi * theta,
        theta,
        status,
        chern,
        bulk_gap,
        cycle_gap,
        link,
    )


def main():
    mu_values = np.linspace(-5, -2, 500)
    Delta_values = np.linspace(0, 0.25, 100)
    jobs = ((mu, d) for d in Delta_values for mu in mu_values)
    target = ROOT / "fig2_phase_diagram_500x100.csv"
    # Publish the file only after all 50,000 calculations have finished.
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", dir=ROOT, suffix=".partial", delete=False
    ) as output:
        temp = Path(output.name)
        try:
            writer = csv.writer(output)
            writer.writerow(FIELDS)
            with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 10)) as pool:
                for result in pool.map(point, jobs, chunksize=4):
                    writer.writerow(csv_row(result))
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(target)
    print(target)


if __name__ == "__main__":
    main()
