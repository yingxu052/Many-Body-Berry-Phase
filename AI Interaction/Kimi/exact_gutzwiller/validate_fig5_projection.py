"""Cross-check projected Fig. 5 links against the full base-3 Fock enumerator."""

import json
from pathlib import Path

from fig5_gutzwiller_berry import FIG5_PARAMETERS, path_points, build_states
from model import TwoOrbitalModel
from finite_g_overlap import finite_g_overlap
from overlap import projected_overlap


def main():
    model = TwoOrbitalModel(4, 4, FIG5_PARAMETERS)
    points = path_points("C", 16)
    states, reference = build_states(model, points)
    checks = []

    for i in (0, len(points) - 1):
        j = (i + 1) % len(points)
        wick = finite_g_overlap(
            states[i].z, states[j].z, model.n_cells, 0.0,
            reference_mask=reference, workers=8,
        )
        fock = projected_overlap(
            states[i].z, states[j].z, model.n_cells,
            parity=0, reference_mask1=reference, reference_mask2=reference,
            workers=8,
        )
        error = abs(wick["normalized_overlap"] - fock["normalized_overlap"])
        check = {
            "left_point": i,
            "right_point": j,
            "wick_overlap": {
                "real": wick["normalized_overlap"].real,
                "imag": wick["normalized_overlap"].imag,
            },
            "fock_overlap": {
                "real": fock["normalized_overlap"].real,
                "imag": fock["normalized_overlap"].imag,
            },
            "absolute_error": error,
        }
        checks.append(check)
        print(i, wick["normalized_overlap"], fock["normalized_overlap"], error)
        assert error < 1e-8

    output = Path(__file__).resolve().parent.parent / "outputs" / "fig5_projection_fock_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"checks": checks}, indent=2) + "\n")


if __name__ == "__main__":
    main()
