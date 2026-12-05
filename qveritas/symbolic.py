"""Symbolic linear algebra (SymPy) for parameterised circuits.

Proves U1(theta) == e^{i phi(theta)} U2(theta) for *all* parameter values by computing
M = U1 U2^dagger symbolically and simplifying M - M[0,0] I to zero and |M[0,0]|^2 to 1.
If simplification is inconclusive, random parameter instances are tried to find a
concrete counterexample.
"""
from __future__ import annotations

import time

import numpy as np
import sympy as sp

from .circuit import GATE_ARITY, Circuit, Gate

MAX_SYMBOLIC_QUBITS = 4


def _sym_1q(name, params):
    I = sp.I
    if name == "id":
        return sp.eye(2)
    if name == "x":
        return sp.Matrix([[0, 1], [1, 0]])
    if name == "y":
        return sp.Matrix([[0, -I], [I, 0]])
    if name == "z":
        return sp.Matrix([[1, 0], [0, -1]])
    if name == "h":
        return sp.Matrix([[1, 1], [1, -1]]) / sp.sqrt(2)
    if name in ("s", "sdg", "t", "tdg"):
        ang = {"s": sp.pi / 2, "sdg": -sp.pi / 2, "t": sp.pi / 4, "tdg": -sp.pi / 4}[name]
        return sp.diag(1, sp.exp(I * ang))
    if name == "sx":
        return sp.Matrix([[1 + I, 1 - I], [1 - I, 1 + I]]) / 2
    if name == "sxdg":
        return sp.Matrix([[1 - I, 1 + I], [1 + I, 1 - I]]) / 2
    t = params[0] if params else None
    if name == "rx":
        return sp.Matrix([[sp.cos(t / 2), -I * sp.sin(t / 2)], [-I * sp.sin(t / 2), sp.cos(t / 2)]])
    if name == "ry":
        return sp.Matrix([[sp.cos(t / 2), -sp.sin(t / 2)], [sp.sin(t / 2), sp.cos(t / 2)]])
    if name == "rz":
        return sp.diag(sp.exp(-I * t / 2), sp.exp(I * t / 2))
    if name == "p":
        return sp.diag(1, sp.exp(I * t))
    if name == "u":
        th, ph, la = params
        return sp.Matrix([[sp.cos(th / 2), -sp.exp(I * la) * sp.sin(th / 2)],
                          [sp.exp(I * ph) * sp.sin(th / 2), sp.exp(I * (ph + la)) * sp.cos(th / 2)]])
    raise ValueError(name)


def _ctrl(u, k=1):
    d = u.shape[0] * 2 ** k
    m = sp.eye(d)
    m[d - u.shape[0]:, d - u.shape[0]:] = u
    return m


def sym_gate_matrix(g: Gate):
    params = [sp.nsimplify(p, [sp.pi], tolerance=1e-12) if not isinstance(p, sp.Basic) else p for p in g.params]
    n = g.name
    if GATE_ARITY[n][0] == 1:
        return _sym_1q(n, params)
    base = {"cx": "x", "cy": "y", "cz": "z", "ch": "h", "cp": "p", "crx": "rx", "cry": "ry", "crz": "rz"}
    if n in base:
        return _ctrl(_sym_1q(base[n], params))
    if n == "swap":
        return sp.Matrix([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    if n == "ccx":
        return _ctrl(_sym_1q("x", []), 2)
    if n == "ccz":
        return _ctrl(_sym_1q("z", []), 2)
    if n == "mcx":
        return _ctrl(_sym_1q("x", []), len(g.qubits) - 1)
    if n == "cswap":
        return _ctrl(sym_gate_matrix(Gate("swap", (0, 1))))
    t = params[0]
    if n == "rzz":
        return sp.diag(sp.exp(-sp.I * t / 2), sp.exp(sp.I * t / 2), sp.exp(sp.I * t / 2), sp.exp(-sp.I * t / 2))
    X, Y = _sym_1q("x", []), _sym_1q("y", [])
    if n == "rxx":
        return sp.cos(t / 2) * sp.eye(4) - sp.I * sp.sin(t / 2) * sp.kronecker_product(X, X)
    if n == "ryy":
        return sp.cos(t / 2) * sp.eye(4) - sp.I * sp.sin(t / 2) * sp.kronecker_product(Y, Y)
    raise ValueError(n)  # pragma: no cover


def _embed(m, qubits, n):
    """Embed a big-endian gate matrix acting on ``qubits`` into the full 2^n space."""
    d = 2 ** n
    k = len(qubits)
    full = sp.zeros(d, d)
    others = [q for q in range(n) if q not in qubits]
    for col in range(d):
        sub_in = 0
        for j, q in enumerate(qubits):
            sub_in |= ((col >> q) & 1) << (k - 1 - j)
        base = col
        for q in qubits:
            base &= ~(1 << q)
        for sub_out in range(2 ** k):
            val = m[sub_out, sub_in]
            if val == 0:
                continue
            row = base
            for j, q in enumerate(qubits):
                if (sub_out >> (k - 1 - j)) & 1:
                    row |= 1 << q
            full[row, col] += val
    del others
    return full


def symbolic_unitary(c: Circuit) -> sp.Matrix:
    if c.num_qubits > MAX_SYMBOLIC_QUBITS:
        raise ValueError(f"symbolic unitary limited to {MAX_SYMBOLIC_QUBITS} qubits")
    u = sp.eye(2 ** c.num_qubits)
    for g in c.gates:
        u = _embed(sym_gate_matrix(g), g.qubits, c.num_qubits) * u
    return u


def _zero(expr) -> bool:
    e = sp.simplify(sp.expand(sp.expand_complex(sp.expand_trig(expr))))
    if e == 0:
        return True
    return sp.simplify(sp.trigsimp(sp.powsimp(e))) == 0


def symbolic_equivalence(c1: Circuit, c2: Circuit, samples: int = 25, seed: int = 0) -> dict:
    t0 = time.perf_counter()
    symbols = sorted(c1.free_symbols() | c2.free_symbols(), key=str)
    # 1) quick numeric refutation on random instances
    from .sim import equal_up_to_phase, unitary
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        vals = {s: float(rng.uniform(-2 * np.pi, 2 * np.pi)) for s in symbols}
        ok, _ = equal_up_to_phase(unitary(c1.bind(vals)), unitary(c2.bind(vals)))
        if not ok:
            return {"method": "symbolic", "equivalent": False, "time": time.perf_counter() - t0,
                    "reason": "unitaries differ for a concrete parameter assignment",
                    "counterexample": {"parameters": {str(k): v for k, v in vals.items()}}}
    # 2) symbolic proof (parameters are angles, hence real)
    real = {s: sp.Symbol(s.name, real=True) for s in symbols}

    def realify(c):
        return Circuit(c.num_qubits, [Gate(g.name, g.qubits, tuple(p.subs(real) if isinstance(p, sp.Basic) else p
                                                                    for p in g.params)) for g in c.gates])
    m = symbolic_unitary(realify(c1)) * symbolic_unitary(realify(c2)).H
    lam = m[0, 0]
    d = m.shape[0]
    for i in range(d):
        for j in range(d):
            target = lam if i == j else 0
            if not _zero(m[i, j] - target):
                return {"method": "symbolic", "equivalent": None, "time": time.perf_counter() - t0,
                        "reason": f"could not simplify entry ({i},{j}) of U1 U2^dag - lambda I to zero; "
                                  f"{samples} random instances agreed"}
    if not _zero(sp.expand(lam * sp.conjugate(lam)) - 1):
        return {"method": "symbolic", "equivalent": None, "time": time.perf_counter() - t0,
                "reason": "|lambda| = 1 could not be proved"}
    return {"method": "symbolic", "equivalent": True, "time": time.perf_counter() - t0,
            "parameters": [str(s) for s in symbols], "global_phase": str(sp.simplify(lam))}
