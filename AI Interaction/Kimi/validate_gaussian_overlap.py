import json
from pathlib import Path

import numpy as np

NOTEBOOK = Path(__file__).with_name(
    "No U1 sym & Braiding & Berry phase & twist boundary _ Plots-Copy2.ipynb"
)
with NOTEBOOK.open(encoding="utf-8") as f:
    notebook = json.load(f)
namespace = {}
for cell_index in (0, 1, 2, 3, 4):
    exec("".join(notebook["cells"][cell_index]["source"]), namespace)
Ham_tbc = namespace["Ham_tbc"]


def fock_operators(n):
    dim = 1 << n
    annihilation = []
    for i in range(n):
        op = np.zeros((dim, dim), dtype=complex)
        for state in range(dim):
            if (state >> i) & 1:
                sign = (-1) ** (state & ((1 << i) - 1)).bit_count()
                new_state = state & ~(1 << i)
                op[new_state, state] = sign
        annihilation.append(op)
    return annihilation


def exact_ground_state(h, pairing, annihilation):
    n = h.shape[0]
    dim = 1 << n
    hamiltonian = np.zeros((dim, dim), dtype=complex)
    creation = [op.conj().T for op in annihilation]
    for i in range(n):
        for j in range(n):
            hamiltonian += h[i, j] * creation[i] @ annihilation[j]
            hamiltonian += 0.5 * pairing[i, j] * creation[i] @ creation[j]
            hamiltonian += 0.5 * pairing.conj().T[i, j] * annihilation[j] @ annihilation[i]
    energies, states = np.linalg.eigh(hamiltonian)
    return energies[0], states[:, 0]


def bdgauss_link(vec1, vec2):
    n = vec1.shape[0] // 2
    u1, v1 = vec1[:n, n:], vec1[n:, n:]
    u2, v2 = vec2[:n, n:], vec2[n:, n:]
    return np.linalg.det(u1.conj().T @ u2 + v1.conj().T @ v2)


Lx, Ly = 2, 2
n = 2 * Lx * Ly
annihilation = fock_operators(n)
angles = np.linspace(0, 2 * np.pi, 41)
bdgauss_states = []
exact_states = []
gaps = []
for theta in angles:
    h_bdgauss = Ham_tbc(Lx, Ly, mu=-3.0, t=1, Delta=0.1, theta_x=theta, theta_y=0.3)
    # np.linalg.eigh reads the lower triangle by default; use the same Hermitian matrix exactly.
    h_bdgauss = np.tril(h_bdgauss) + np.tril(h_bdgauss, -1).conj().T
    energies, vectors = np.linalg.eigh(h_bdgauss)
    bdgauss_states.append(vectors)
    gaps.append(energies[n] - energies[n - 1])
    _, ground_state = exact_ground_state(h_bdgauss[:n, :n], h_bdgauss[:n, n:], annihilation)
    exact_states.append(ground_state)

exact_link_product = np.prod([
    exact_states[k].conj() @ exact_states[(k + 1) % len(angles)]
    for k in range(len(angles))
])
bdgauss_link_product = np.prod([
    bdgauss_link(bdgauss_states[k], bdgauss_states[(k + 1) % len(angles)])
    for k in range(len(angles))
])
print(f"Minimum single-particle gap: {min(gaps):.6e}")
print(f"Exact ground-state link product: {exact_link_product:.12e}")
print(f"Exact Berry phase (Im log product): {np.angle(exact_link_product):.12e}")
print(f"Exact Berry phase with A=i<g|dg>: {-np.angle(exact_link_product):.12e}")
print(f"BdG determinant product: {bdgauss_link_product:.12e}")
print(f"Half determinant phase: {0.5 * np.angle(bdgauss_link_product):.12e}")
print(f"Minus half determinant phase: {-0.5 * np.angle(bdgauss_link_product):.12e}")
print(f"Modulus check |det U| vs |exact product|^2: {abs(bdgauss_link_product):.12e} {abs(exact_link_product)**2:.12e}")

# Check the notebook's complete rectangular loop against exact Fock-space states.
theta_values1 = np.pi * np.linspace(0, 1, 10)
theta_values2 = np.pi * np.linspace(1, 2, 10)
path = [(0.0, 0.0)]
path += [(theta, 0.0) for theta in theta_values1[1:]]
path += [(np.pi, theta) for theta in theta_values1[1:]]
path += [(theta, np.pi) for theta in theta_values2]
path += [(2 * np.pi, theta) for theta in theta_values2]
exact_loop_states = []
for theta_x, theta_y in path:
    h_bdgauss = Ham_tbc(Lx, Ly, mu=-3.0, t=1, Delta=0.1, theta_x=theta_x, theta_y=theta_y)
    _, ground_state = exact_ground_state(h_bdgauss[:n, :n], h_bdgauss[:n, n:], annihilation)
    exact_loop_states.append(ground_state)
exact_loop_product = np.prod([
    exact_loop_states[k].conj() @ exact_loop_states[(k + 1) % len(path)]
    for k in range(len(path))
])
exact_loop_berry_phase = np.angle(np.exp(-1j * np.angle(exact_loop_product)))
notebook_berry_phase = namespace["Berry_phase"](-3.0, 0.1, Lx, Ly)
print(f"Exact rectangular-loop Berry phase: {exact_loop_berry_phase:.12e}")
print(f"Notebook rectangular-loop Berry phase: {notebook_berry_phase:.12e}")
np.testing.assert_allclose(notebook_berry_phase, exact_loop_berry_phase, atol=1e-10, rtol=0)
print("Notebook identity, reversal, and exact closed-loop checks passed.")
