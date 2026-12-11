"""Exact Fig.-5 Berry phases with double-occupancy Gutzwiller projection.

Projection convention (the manuscript's convention):
    |Psi(g)> = product_r [1 - g n_{c,r} n_{d,r}] |Psi_G>.
Thus g=0 is unprojected and g=1 completely removes double occupancy.

The g>0 overlaps are exact Wick/Pfaffian subset sums, not Monte Carlo estimates.
For a 4x4 lattice each link evaluates all 2^16 subsets for its norms and cross
overlap. Checkpoints allow an interrupted calculation to resume.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from finite_g_overlap import finite_g_overlap
from majorana_chern import bloch_bdg, bloch_normal
from model import ModelParameters, TwoOrbitalModel, gaussian_bcs_state


ROOT = Path(__file__).resolve().parent
FIG5_PARAMETERS = ModelParameters(
    t=1.0,
    t1=1.0,
    m=-2.0,
    delta_p=0.25,
    delta_s=0.125,
    alpha_x=0.17,
    alpha_y=0.29,
)
VERTICES = {
    "C": np.array([
        [0.0, 0.0],
        [np.pi, 0.0],
        [np.pi, np.pi],
        [2.0 * np.pi, np.pi],
        [2.0 * np.pi, 2.0 * np.pi],
    ]),
    "R": np.array([
        [0.0, 0.0],
        [np.pi, 0.0],
        [2.0 * np.pi, 0.0],
        [2.0 * np.pi, np.pi],
        [2.0 * np.pi, 2.0 * np.pi],
    ]),
}


def path_points(cycle: str, steps_per_leg: int) -> np.ndarray:
    """Return all links' initial points; the final link closes to points[0]."""
    vertices = VERTICES[cycle]
    return np.array([
        (1.0 - step / steps_per_leg) * vertices[leg]
        + (step / steps_per_leg) * vertices[leg + 1]
        for leg in range(4)
        for step in range(steps_per_leg)
    ])


def validate_bloch_convention(model: TwoOrbitalModel) -> float:
    """Compare the untwisted real-space and Bloch Hamiltonians on allowed k."""
    if model.lx != model.ly:
        raise ValueError("This validation helper currently assumes Lx=Ly")
    length = model.lx
    n_cells = model.n_cells
    n_modes = model.n_modes
    h, delta = model.normal_and_pairing_blocks(0.0, 0.0)
    fourier = np.zeros((n_modes, n_modes), dtype=np.complex128)
    momenta = []
    for y in range(length):
        for x in range(length):
            cell = model.cell(x, y)
            for ky_index in range(length):
                for kx_index in range(length):
                    kx = 2.0 * np.pi * kx_index / length
                    ky = 2.0 * np.pi * ky_index / length
                    kcell = ky_index * length + kx_index
                    if cell == 0:
                        momenta.append((kx, ky))
                    phase = np.exp(-1j * (kx * x + ky * y)) / np.sqrt(n_cells)
                    for orbital in range(2):
                        fourier[2 * cell + orbital, 2 * kcell + orbital] = phase
    h_k = fourier.conj().T @ h @ fourier
    delta_k = fourier.conj().T @ delta @ fourier.conj()
    largest_normal = 0.0
    largest_pairing = 0.0
    for index, (kx, ky) in enumerate(momenta):
        modes = [2 * index, 2 * index + 1]
        kx_index = index % length
        ky_index = index // length
        negative_index = ((-ky_index) % length) * length + ((-kx_index) % length)
        negative_modes = [2 * negative_index, 2 * negative_index + 1]
        normal_error = np.max(np.abs(
            h_k[np.ix_(modes, modes)] - bloch_normal(kx, ky, model.params)
        ))
        # The pairing entry multiplying c_k^dagger c_-k^dagger lives in
        # row k and column -k of F^dagger Delta F^*.
        pairing_error = np.max(np.abs(
            delta_k[np.ix_(modes, negative_modes)]
            - bloch_bdg(kx, ky, model.params)[:2, 2:]
        ))
        largest_normal = max(largest_normal, float(normal_error))
        largest_pairing = max(largest_pairing, float(pairing_error))
    largest_error = max(largest_normal, largest_pairing)
    if largest_error > 1.0e-10:
        raise RuntimeError(
            f"Real-space/Bloch mismatch: total={largest_error:.3e}, "
            f"normal={largest_normal:.3e}, pairing={largest_pairing:.3e}"
        )
    return largest_error


def build_states(model: TwoOrbitalModel, points: np.ndarray):
    """Build all Gaussian states in one common Slater-reference convention."""
    initial = gaussian_bcs_state(model.bdg_hamiltonian(*points[0]))
    reference = initial.reference_mask
    states = [initial]
    for point in points[1:]:
        states.append(gaussian_bcs_state(
            model.bdg_hamiltonian(*point), reference_mask=reference,
        ))
    parities = {state.parity for state in states}
    if parities != {0}:
        raise ValueError(f"The loop does not remain in the even-parity sector: {parities}")
    return states, reference


def read_checkpoint(path: Path):
    records = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            records[(record["cycle"], record["g"], record["initial_point"])] = record
    return records


def compute_cycle_links(
    model: TwoOrbitalModel,
    cycle: str,
    points: np.ndarray,
    states,
    reference: int,
    g: float,
    workers: int,
    checkpoint_path: Path,
    completed,
):
    links = []
    for index in range(len(points)):
        key = (cycle, g, index)
        if key in completed:
            links.append(completed[key])
            continue
        next_index = (index + 1) % len(points)
        # finite_g_overlap uses P(q)=1-(1-q)n_c n_d, whereas this driver
        # uses the manuscript's P(g)=1-g n_c n_d. Therefore q=1-g.
        result = finite_g_overlap(
            states[index].z,
            states[next_index].z,
            model.n_cells,
            1.0 - g,
            reference_mask=reference,
            workers=workers,
        )
        overlap = result["normalized_overlap"]
        record = {
            "cycle": cycle,
            "g": g,
            "initial_point": index,
            "final_point": next_index,
            "phi_initial": points[index].tolist(),
            "phi_final": points[next_index].tolist(),
            "normalized_overlap": {"real": overlap.real, "imag": overlap.imag},
            "magnitude": abs(overlap),
            "phase": float(np.angle(overlap)),
            "norm1_fraction": result["norm1_fraction"],
            "norm2_fraction": result["norm2_fraction"],
            "elapsed_seconds": result["elapsed_seconds"],
        }
        with checkpoint_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        completed[key] = record
        links.append(record)
        print(
            f"  {cycle} g={g:.3f} link {index:03d}->{next_index:03d}: "
            f"phase={record['phase']:+.10f}, |O|={record['magnitude']:.10f}, "
            f"time={record['elapsed_seconds']:.3f} s",
            flush=True,
        )
    links.sort(key=lambda link: link["initial_point"])
    total_unwrapped = math.fsum(link["phase"] for link in links)
    wrapped = float(np.angle(np.exp(1j * total_unwrapped)))
    return {
        "g": g,
        "number_of_links": len(links),
        "total_unwrapped_link_phase_radians": total_unwrapped,
        "berry_phase_radians": wrapped,
        "berry_phase_over_pi": wrapped / np.pi,
        "minimum_link_magnitude": min(link["magnitude"] for link in links),
        "minimum_norm_fraction": min(
            min(link["norm1_fraction"], link["norm2_fraction"]) for link in links
        ),
        "links": links,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lx", type=int, default=4)
    parser.add_argument("--ly", type=int, default=4)
    parser.add_argument("--steps-per-leg", type=int, default=16)
    parser.add_argument("--g-values", default="0,1", help="Paper convention: 0=unprojected, 1=full")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.steps_per_leg < 1:
        raise ValueError("steps-per-leg must be positive")
    g_values = [float(value) for value in args.g_values.split(",")]
    if any(g < 0.0 or g > 1.0 for g in g_values):
        raise ValueError("Every g must lie between zero and one")
    if args.lx * args.ly > 16 and any(g > 0.0 for g in g_values):
        raise ValueError("The exact projected evaluator supports at most 16 unit cells")
    output = args.output or ROOT.parent / "outputs" / (
        f"fig5_gutzwiller_{args.lx}x{args.ly}_m{args.steps_per_leg}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output.with_suffix(".jsonl")
    completed = read_checkpoint(checkpoint_path)
    if completed:
        print(f"Loaded {len(completed)} checkpointed links from {checkpoint_path}")

    model = TwoOrbitalModel(args.lx, args.ly, FIG5_PARAMETERS)
    bloch_error = validate_bloch_convention(model)
    closure_error = float(np.linalg.norm(
        model.bdg_hamiltonian(2.0 * np.pi, 2.0 * np.pi)
        - model.bdg_hamiltonian(0.0, 0.0)
    ))
    print(f"Real-space/Bloch maximum error: {bloch_error:.3e}")
    print(f"Hamiltonian closure error: {closure_error:.3e}")

    payload = {
        "lattice": [args.lx, args.ly],
        "parameters": vars(FIG5_PARAMETERS),
        "projection_convention": "P(g)=product_r[1-g n_{c,r} n_{d,r}]; g=0 unprojected, g=1 full",
        "method": "Exact normalized Gaussian/Gutzwiller overlaps using Wick-Pfaffian subset sums",
        "steps_per_leg": args.steps_per_leg,
        "path_vertices": {cycle: vertices.tolist() for cycle, vertices in VERTICES.items()},
        "real_space_bloch_maximum_error": bloch_error,
        "hamiltonian_endpoint_closure_error": closure_error,
        "cycles": {},
        "topological_subtraction": {},
    }

    for cycle in ("C", "R"):
        points = path_points(cycle, args.steps_per_leg)
        states, reference = build_states(model, points)
        print(
            f"Cycle {cycle}: {len(points)} links, minimum gap="
            f"{min(state.gap for state in states):.10f}, reference={reference}, "
            f"max condition={max(state.reference_condition for state in states):.3e}"
        )
        cycle_payload = {
            "minimum_bdg_gap": min(state.gap for state in states),
            "parities": sorted({state.parity for state in states}),
            "reference_mask": reference,
            "maximum_reference_condition": max(state.reference_condition for state in states),
            "results": {},
        }
        for g in g_values:
            result = compute_cycle_links(
                model, cycle, points, states, reference, g,
                args.workers, checkpoint_path, completed,
            )
            cycle_payload["results"][str(g)] = result
            print(
                f"Cycle {cycle}, g={g:.3f}: theta={result['berry_phase_radians']:+.12f} rad, "
                f"theta/pi={result['berry_phase_over_pi']:+.12f}",
                flush=True,
            )
        payload["cycles"][cycle] = cycle_payload

    for g in g_values:
        key = str(g)
        phase_c = payload["cycles"]["C"]["results"][key]
        phase_r = payload["cycles"]["R"]["results"][key]
        unwrapped = (
            phase_c["total_unwrapped_link_phase_radians"]
            - phase_r["total_unwrapped_link_phase_radians"]
        )
        wrapped = float(np.angle(np.exp(1j * unwrapped)))
        payload["topological_subtraction"][key] = {
            "g": g,
            "unwrapped_theta_C_minus_theta_R_radians": unwrapped,
            "theta_top_radians": wrapped,
            "theta_top_over_pi": wrapped / np.pi,
        }
        print(
            f"theta_top(g={g:.3f}) = {wrapped:+.12f} rad = "
            f"{wrapped / np.pi:+.12f} pi",
            flush=True,
        )

    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    print(f"Result file: {output.resolve()}")


if __name__ == "__main__":
    main()
