"""Circuit intermediate representation (IR) used by every Q-VERITAS verifier.

Conventions
-----------
* Qubit ``q`` corresponds to bit ``q`` of a computational-basis index
  (little-endian, the Qiskit convention). Bitstrings are printed with
  qubit 0 as the right-most character.
* A gate's matrix is written big-endian over the gate's *listed* qubits:
  the first listed qubit is the most significant bit of the gate matrix.
  ``cx(c, t)`` therefore has the textbook matrix with the control as MSB.
* Gate parameters are floats or SymPy expressions (symbolic circuits).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

try:  # sympy is a hard dependency, but keep import local-friendly
    import sympy as sp
except ImportError:  # pragma: no cover
    sp = None

# --------------------------------------------------------------------------
# Gate catalogue
# --------------------------------------------------------------------------
# name -> (number of qubits, number of params). -1 qubits = variadic (mcx).
GATE_ARITY: dict[str, tuple[int, int]] = {
    "id": (1, 0), "x": (1, 0), "y": (1, 0), "z": (1, 0), "h": (1, 0),
    "s": (1, 0), "sdg": (1, 0), "t": (1, 0), "tdg": (1, 0),
    "sx": (1, 0), "sxdg": (1, 0),
    "rx": (1, 1), "ry": (1, 1), "rz": (1, 1), "p": (1, 1), "u": (1, 3),
    "cx": (2, 0), "cy": (2, 0), "cz": (2, 0), "ch": (2, 0), "swap": (2, 0),
    "cp": (2, 1), "crx": (2, 1), "cry": (2, 1), "crz": (2, 1),
    "rzz": (2, 1), "rxx": (2, 1), "ryy": (2, 1),
    "ccx": (3, 0), "ccz": (3, 0), "cswap": (3, 0),
    "mcx": (-1, 0),
}

SELF_INVERSE = {"id", "x", "y", "z", "h", "cx", "cy", "cz", "ch", "swap", "ccx", "ccz", "cswap", "mcx"}
INVERSE_NAME = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx"}
ROTATIONS = {"rx", "ry", "rz", "p", "cp", "crx", "cry", "crz", "rzz", "rxx", "ryy"}
DIAGONAL = {"id", "z", "s", "sdg", "t", "tdg", "rz", "p", "cz", "cp", "crz", "rzz", "ccz"}
CLIFFORD_T = {"id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "cx", "cy", "cz", "swap", "ccx", "ccz", "cswap", "mcx"}


@dataclass(frozen=True)
class Gate:
    name: str
    qubits: tuple[int, ...]
    params: tuple = ()

    def __post_init__(self):
        if self.name not in GATE_ARITY:
            raise ValueError(f"unsupported gate '{self.name}'")
        nq, npar = GATE_ARITY[self.name]
        if nq != -1 and len(self.qubits) != nq:
            raise ValueError(f"gate {self.name} expects {nq} qubits, got {self.qubits}")
        if nq == -1 and len(self.qubits) < 1:
            raise ValueError("mcx needs at least a target")
        if len(self.params) != npar:
            raise ValueError(f"gate {self.name} expects {npar} params, got {self.params}")
        if len(set(self.qubits)) != len(self.qubits):
            raise ValueError(f"gate {self.name} has repeated qubits {self.qubits}")

    # ------------------------------------------------------------------
    @property
    def is_symbolic(self) -> bool:
        return any(not _is_number(p) for p in self.params)

    def inverse(self) -> "Gate":
        n = self.name
        if n in SELF_INVERSE:
            return self
        if n in INVERSE_NAME:
            return Gate(INVERSE_NAME[n], self.qubits)
        if n in ROTATIONS:
            return Gate(n, self.qubits, (-self.params[0],))
        if n == "u":
            th, ph, la = self.params
            return Gate("u", self.qubits, (-th, -la, -ph))
        raise ValueError(f"no inverse rule for {n}")  # pragma: no cover

    def remap(self, mapping: dict[int, int] | Sequence[int]) -> "Gate":
        return Gate(self.name, tuple(mapping[q] for q in self.qubits), self.params)

    def key(self) -> tuple:
        return (self.name, self.qubits, tuple(_param_key(p) for p in self.params))

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        ps = f"({', '.join(_fmt_param(p) for p in self.params)})" if self.params else ""
        return f"{self.name}{ps} " + ",".join(f"q{q}" for q in self.qubits)


def _is_number(p) -> bool:
    if isinstance(p, (int, float, np.floating, np.integer)):
        return True
    if sp is not None and isinstance(p, sp.Basic):
        return not p.free_symbols
    return False


def _param_key(p):
    if isinstance(p, (int, float, np.floating, np.integer)):
        return round(float(p), 12)
    if sp is not None and isinstance(p, sp.Basic) and not p.free_symbols:
        return round(float(p), 12)
    return str(p)


def _fmt_param(p) -> str:
    if _is_number(p):
        v = float(p)
        for k in range(-16, 17):
            if k and abs(v - k * math.pi / 8) < 1e-12:
                num = sp.Rational(k, 8) if sp else k / 8
                return f"{num}*pi"
        return f"{v:.12g}"
    return str(p)


def to_float(p) -> float:
    return float(p)


# --------------------------------------------------------------------------
# Circuit
# --------------------------------------------------------------------------
@dataclass
class Circuit:
    num_qubits: int
    gates: list[Gate] = field(default_factory=list)
    name: str = "circuit"
    global_phase: float = 0.0
    measured: dict[int, int] | None = None  # qubit -> classical bit (final measurements)

    # -------------------------------------------------------------- building
    def add(self, name: str, *qubits: int, params: Iterable = ()) -> "Circuit":
        g = Gate(name, tuple(int(q) for q in qubits), tuple(params))
        for q in g.qubits:
            if not 0 <= q < self.num_qubits:
                raise ValueError(f"qubit {q} out of range for {self.num_qubits}-qubit circuit")
        self.gates.append(g)
        return self

    def append(self, g: Gate) -> "Circuit":
        return self.add(g.name, *g.qubits, params=g.params)

    def __getattr__(self, item):
        # sugar: c.h(0), c.cx(0, 1), c.rz(theta, 0)
        if item in GATE_ARITY:
            nparams = GATE_ARITY[item][1]

            def builder(*args):
                params, qubits = args[:nparams], args[nparams:]
                return self.add(item, *qubits, params=params)

            return builder
        raise AttributeError(item)

    # -------------------------------------------------------------- queries
    def __len__(self) -> int:
        return len(self.gates)

    def copy(self, name: str | None = None) -> "Circuit":
        return Circuit(self.num_qubits, list(self.gates), name or self.name, self.global_phase,
                       dict(self.measured) if self.measured else None)

    def inverse(self) -> "Circuit":
        return Circuit(self.num_qubits, [g.inverse() for g in reversed(self.gates)],
                       f"{self.name}_dg", -self.global_phase)

    def compose(self, other: "Circuit") -> "Circuit":
        if other.num_qubits != self.num_qubits:
            raise ValueError("width mismatch")
        return Circuit(self.num_qubits, self.gates + other.gates, f"{self.name}+{other.name}",
                       self.global_phase + other.global_phase)

    def depth(self) -> int:
        level = [0] * self.num_qubits
        for g in self.gates:
            d = max(level[q] for q in g.qubits) + 1
            for q in g.qubits:
                level[q] = d
        return max(level, default=0)

    def gate_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for g in self.gates:
            out[g.name] = out.get(g.name, 0) + 1
        return dict(sorted(out.items()))

    def gate_set(self) -> set[str]:
        return {g.name for g in self.gates}

    @property
    def is_symbolic(self) -> bool:
        return any(g.is_symbolic for g in self.gates)

    def free_symbols(self) -> set:
        out = set()
        for g in self.gates:
            for p in g.params:
                if sp is not None and isinstance(p, sp.Basic):
                    out |= p.free_symbols
        return out

    def bind(self, values: dict) -> "Circuit":
        new = []
        for g in self.gates:
            ps = tuple(float(p.subs(values)) if (sp is not None and isinstance(p, sp.Basic)) else p
                       for p in g.params)
            new.append(Gate(g.name, g.qubits, ps))
        return Circuit(self.num_qubits, new, self.name, self.global_phase, self.measured)

    def is_clifford_t(self) -> bool:
        for g in self.gates:
            if g.name in CLIFFORD_T:
                continue
            if g.name in ("rz", "p") and not g.is_symbolic and _multiple_of(g.params[0], math.pi / 4):
                continue
            if g.name in ("sx", "sxdg"):
                continue
            return False
        return True

    def is_classical_reversible(self) -> bool:
        return all(g.name in {"id", "x", "cx", "ccx", "mcx", "swap", "cswap"} for g in self.gates)

    def is_phase_polynomial(self) -> bool:
        ok = {"id", "x", "cx", "swap", "z", "s", "sdg", "t", "tdg", "cz", "ccz"}
        for g in self.gates:
            if g.name in ok:
                continue
            if g.name in ("rz", "p") and not g.is_symbolic and _multiple_of(g.params[0], math.pi / 4):
                continue
            return False
        return True

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(f"n={self.num_qubits};".encode())
        for g in self.gates:
            h.update(repr(g.key()).encode())
        return h.hexdigest()

    def summary(self) -> dict:
        return {"name": self.name, "num_qubits": self.num_qubits, "num_gates": len(self.gates),
                "depth": self.depth(), "gate_counts": self.gate_counts(),
                "symbolic": self.is_symbolic, "fingerprint": self.fingerprint()[:16]}

    def __str__(self) -> str:  # pragma: no cover
        return f"Circuit({self.name}, n={self.num_qubits}, gates={len(self.gates)})\n" + \
            "\n".join(f"  {g}" for g in self.gates)


def _multiple_of(value, unit, tol: float = 1e-9) -> bool:
    r = float(value) / unit
    return abs(r - round(r)) < tol


def angle_eighths(value, tol: float = 1e-9) -> int | None:
    """Return k such that value == k*pi/4 (mod 2pi) as an integer in [0, 8), else None."""
    if not _is_number(value):
        return None
    r = float(value) / (math.pi / 4)
    if abs(r - round(r)) > tol:
        return None
    return int(round(r)) % 8


# --------------------------------------------------------------------------
# Numeric gate matrices (big-endian over listed qubits)
# --------------------------------------------------------------------------
_SQ2 = 1 / math.sqrt(2)
_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) * _SQ2


def _rx(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def _ry(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _rz(t):
    return np.array([[np.exp(-0.5j * t), 0], [0, np.exp(0.5j * t)]], dtype=complex)


def _p(t):
    return np.array([[1, 0], [0, np.exp(1j * t)]], dtype=complex)


def _u(th, ph, la):
    c, s = math.cos(th / 2), math.sin(th / 2)
    return np.array([[c, -np.exp(1j * la) * s], [np.exp(1j * ph) * s, np.exp(1j * (ph + la)) * c]], dtype=complex)


def controlled(u: np.ndarray, num_controls: int = 1) -> np.ndarray:
    d = u.shape[0]
    full = np.eye(d * 2 ** num_controls, dtype=complex)
    full[-d:, -d:] = u
    return full


def single_qubit_matrix(name: str, params: Sequence[float]) -> np.ndarray:
    p = [float(x) for x in params]
    return {
        "id": lambda: _I2, "x": lambda: _X, "y": lambda: _Y, "z": lambda: _Z, "h": lambda: _H,
        "s": lambda: _p(math.pi / 2), "sdg": lambda: _p(-math.pi / 2),
        "t": lambda: _p(math.pi / 4), "tdg": lambda: _p(-math.pi / 4),
        "sx": lambda: 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]),
        "sxdg": lambda: 0.5 * np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]]),
        "rx": lambda: _rx(p[0]), "ry": lambda: _ry(p[0]), "rz": lambda: _rz(p[0]),
        "p": lambda: _p(p[0]), "u": lambda: _u(*p),
    }[name]()


def gate_matrix(g: Gate) -> np.ndarray:
    """Dense numeric matrix of a gate (big-endian over ``g.qubits``)."""
    if g.is_symbolic:
        raise ValueError(f"gate {g} has unbound symbolic parameters")
    n, p = g.name, [float(x) for x in g.params]
    if GATE_ARITY[n][0] == 1:
        return single_qubit_matrix(n, p)
    if n == "cx":
        return controlled(_X)
    if n == "cy":
        return controlled(_Y)
    if n == "cz":
        return controlled(_Z)
    if n == "ch":
        return controlled(_H)
    if n == "cp":
        return controlled(_p(p[0]))
    if n == "crx":
        return controlled(_rx(p[0]))
    if n == "cry":
        return controlled(_ry(p[0]))
    if n == "crz":
        return controlled(_rz(p[0]))
    if n == "swap":
        return np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    if n == "rzz":
        t = p[0]
        return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t), np.exp(0.5j * t), np.exp(-0.5j * t)])
    if n == "rxx":
        c, s = math.cos(p[0] / 2), math.sin(p[0] / 2)
        return c * np.eye(4) - 1j * s * np.kron(_X, _X)
    if n == "ryy":
        c, s = math.cos(p[0] / 2), math.sin(p[0] / 2)
        return c * np.eye(4) - 1j * s * np.kron(_Y, _Y)
    if n == "ccx":
        return controlled(_X, 2)
    if n == "ccz":
        return controlled(_Z, 2)
    if n == "cswap":
        return controlled(gate_matrix(Gate("swap", (0, 1))), 1)
    if n == "mcx":
        return controlled(_X, len(g.qubits) - 1)
    raise ValueError(n)  # pragma: no cover


# --------------------------------------------------------------------------
# Decomposition into (multi-)controlled single-qubit gates
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ControlledOp:
    """U applied on ``target`` when all ``controls`` are |1>. Used by DD/SMT back-ends."""
    matrix_key: tuple
    target: int
    controls: tuple[int, ...]
    matrix: np.ndarray = field(compare=False, hash=False, repr=False)


def _cop(u: np.ndarray, target: int, controls=()) -> ControlledOp:
    key = tuple(np.round(u, 12).flatten().tolist())
    return ControlledOp(key, target, tuple(controls), u)


def to_controlled_ops(circuit: Circuit) -> list[ControlledOp]:
    """Exact decomposition of every gate into controlled single-qubit operations."""
    ops: list[ControlledOp] = []
    for g in circuit.gates:
        n, q, p = g.name, g.qubits, [float(x) for x in g.params]
        if GATE_ARITY[n][0] == 1:
            if n != "id":
                ops.append(_cop(single_qubit_matrix(n, p), q[0]))
        elif n in ("cx", "cy", "cz", "ch", "cp", "crx", "cry", "crz"):
            base = {"cx": "x", "cy": "y", "cz": "z", "ch": "h", "cp": "p", "crx": "rx", "cry": "ry", "crz": "rz"}[n]
            ops.append(_cop(single_qubit_matrix(base, p), q[1], (q[0],)))
        elif n == "ccx":
            ops.append(_cop(_X, q[2], (q[0], q[1])))
        elif n == "ccz":
            ops.append(_cop(_Z, q[2], (q[0], q[1])))
        elif n == "mcx":
            ops.append(_cop(_X, q[-1], q[:-1]))
        elif n == "swap":
            a, b = q
            ops += [_cop(_X, b, (a,)), _cop(_X, a, (b,)), _cop(_X, b, (a,))]
        elif n == "cswap":
            c, a, b = q
            ops += [_cop(_X, a, (b,)), _cop(_X, b, (c, a)), _cop(_X, a, (b,))]
        elif n == "rzz":
            a, b = q
            ops += [_cop(_X, b, (a,)), _cop(_rz(p[0]), b), _cop(_X, b, (a,))]
        elif n == "rxx":
            a, b = q
            ops += [_cop(_H, a), _cop(_H, b), _cop(_X, b, (a,)), _cop(_rz(p[0]), b),
                    _cop(_X, b, (a,)), _cop(_H, a), _cop(_H, b)]
        elif n == "ryy":
            a, b = q
            rxp, rxm = _rx(math.pi / 2), _rx(-math.pi / 2)
            ops += [_cop(rxp, a), _cop(rxp, b), _cop(_X, b, (a,)), _cop(_rz(p[0]), b),
                    _cop(_X, b, (a,)), _cop(rxm, a), _cop(rxm, b)]
        else:  # pragma: no cover
            raise ValueError(f"cannot decompose {n}")
    return ops
