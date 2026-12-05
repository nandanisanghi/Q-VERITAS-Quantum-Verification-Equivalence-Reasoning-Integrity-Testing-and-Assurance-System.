"""Dense state-vector / unitary simulation with NumPy (the numerical verifier back-end)."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .circuit import Circuit, gate_matrix

MAX_STATEVECTOR_QUBITS = 24
MAX_UNITARY_QUBITS = 12


def _apply(state: np.ndarray, mat: np.ndarray, qubits: Sequence[int], n: int) -> np.ndarray:
    """Apply ``mat`` (big-endian over ``qubits``) to a tensor of shape (2,)*n + batch."""
    k = len(qubits)
    g = mat.reshape((2,) * (2 * k))
    axes = [n - 1 - q for q in qubits]
    out = np.tensordot(g, state, axes=(list(range(k, 2 * k)), axes))
    # tensordot puts the gate's output axes first; move them back into place
    return np.moveaxis(out, list(range(k)), axes)


def statevector(circuit: Circuit, initial: np.ndarray | str | int | None = None) -> np.ndarray:
    n = circuit.num_qubits
    if n > MAX_STATEVECTOR_QUBITS:
        raise ValueError(f"{n} qubits exceeds the state-vector limit of {MAX_STATEVECTOR_QUBITS}")
    psi = prepare_state(n, initial)
    st = psi.reshape((2,) * n) if n else psi
    for g in circuit.gates:
        st = _apply(st, gate_matrix(g), g.qubits, n)
    out = st.reshape(-1)
    if circuit.global_phase:
        out = out * np.exp(1j * circuit.global_phase)
    return out


def unitary(circuit: Circuit) -> np.ndarray:
    n = circuit.num_qubits
    if n > MAX_UNITARY_QUBITS:
        raise ValueError(f"{n} qubits exceeds the dense-unitary limit of {MAX_UNITARY_QUBITS}")
    d = 2 ** n
    st = np.eye(d, dtype=complex).reshape((2,) * n + (d,))
    for g in circuit.gates:
        st = _apply(st, gate_matrix(g), g.qubits, n)
    u = st.reshape(d, d)
    if circuit.global_phase:
        u = u * np.exp(1j * circuit.global_phase)
    return u


# ---------------------------------------------------------------- input states
_PRODUCT = {
    "0": np.array([1, 0], dtype=complex), "1": np.array([0, 1], dtype=complex),
    "+": np.array([1, 1], dtype=complex) / math.sqrt(2), "-": np.array([1, -1], dtype=complex) / math.sqrt(2),
    "r": np.array([1, 1j], dtype=complex) / math.sqrt(2), "l": np.array([1, -1j], dtype=complex) / math.sqrt(2),
}


def prepare_state(n: int, initial=None) -> np.ndarray:
    """Build an input state.

    ``initial`` may be None (|0..0>), an integer basis index, a label string over
    {0,1,+,-,r,l} written with qubit 0 right-most, or an explicit amplitude vector.
    """
    d = 2 ** n
    if initial is None:
        v = np.zeros(d, dtype=complex)
        v[0] = 1
        return v
    if isinstance(initial, (int, np.integer)):
        v = np.zeros(d, dtype=complex)
        v[int(initial)] = 1
        return v
    if isinstance(initial, str):
        label = initial.replace(" ", "").replace("_", "")
        if len(label) != n:
            raise ValueError(f"input label '{initial}' has {len(label)} symbols, circuit has {n} qubits")
        v = np.array([1], dtype=complex)
        for ch in label:  # left-most char = highest qubit = most significant
            if ch not in _PRODUCT:
                raise ValueError(f"bad input symbol '{ch}'")
            v = np.kron(v, _PRODUCT[ch])
        return v
    v = np.asarray(initial, dtype=complex).reshape(-1)
    if v.size != d:
        raise ValueError("initial state has wrong dimension")
    return v


def random_state(n: int, rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return v / np.linalg.norm(v)


def random_product_state(n: int, rng: np.random.Generator) -> np.ndarray:
    v = np.array([1], dtype=complex)
    for _ in range(n):
        a = rng.normal(size=2) + 1j * rng.normal(size=2)
        v = np.kron(v, a / np.linalg.norm(a))
    return v


# ---------------------------------------------------------------- measurement
def probabilities(state: np.ndarray, qubits: Sequence[int] | None = None) -> np.ndarray:
    """Marginal probabilities over ``qubits`` (outcome index bit j = qubits[j])."""
    n = int(round(math.log2(state.size)))
    p = np.abs(state) ** 2
    if qubits is None or list(qubits) == list(range(n)):
        return p
    t = p.reshape((2,) * n)
    keep_axes = [n - 1 - q for q in qubits]
    drop = tuple(a for a in range(n) if a not in keep_axes)
    m = t.sum(axis=drop)
    # remaining axes are in increasing axis order; reorder to (q_{k-1}, ..., q_0)
    remaining = sorted(keep_axes)
    order = [remaining.index(n - 1 - q) for q in reversed(list(qubits))]
    return np.transpose(m, order).reshape(-1)


def distribution(state: np.ndarray, qubits: Sequence[int] | None = None, cutoff: float = 1e-12) -> dict[str, float]:
    n = int(round(math.log2(state.size)))
    qs = list(range(n)) if qubits is None else list(qubits)
    p = probabilities(state, qs)
    k = len(qs)
    return {format(i, f"0{k}b"): float(v) for i, v in enumerate(p) if v > cutoff}


def sample(state: np.ndarray, shots: int, rng: np.random.Generator, qubits=None) -> dict[str, int]:
    n = int(round(math.log2(state.size)))
    qs = list(range(n)) if qubits is None else list(qubits)
    p = probabilities(state, qs)
    p = p / p.sum()
    counts = rng.multinomial(shots, p)
    k = len(qs)
    return {format(i, f"0{k}b"): int(c) for i, c in enumerate(counts) if c}


def reduced_density_matrix(state: np.ndarray, keep: Sequence[int]) -> np.ndarray:
    n = int(round(math.log2(state.size)))
    t = state.reshape((2,) * n)
    keep_axes = [n - 1 - q for q in sorted(keep, reverse=True)]
    other = [a for a in range(n) if a not in keep_axes]
    m = np.transpose(t, keep_axes + other).reshape(2 ** len(keep_axes), -1)
    return m @ m.conj().T


def fidelity(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real))


def equal_up_to_phase(u: np.ndarray, v: np.ndarray, tol: float = 1e-8) -> tuple[bool, complex]:
    """Is u == e^{i phi} v ?  Returns (flag, phase factor)."""
    idx = np.unravel_index(np.argmax(np.abs(v)), v.shape)
    if abs(v[idx]) < tol:
        return bool(np.allclose(u, v, atol=tol)), 1.0
    ph = u[idx] / v[idx]
    if abs(abs(ph) - 1) > 1e-6:
        return False, ph
    return bool(np.allclose(u, ph * v, atol=tol)), ph
