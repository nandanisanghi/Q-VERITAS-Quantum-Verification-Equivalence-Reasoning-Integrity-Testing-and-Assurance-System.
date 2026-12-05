"""Exact (proof-grade) arithmetic for Clifford+T circuits.

Every amplitude produced by a Clifford+T circuit lies in the ring
D[w] = Z[w, 1/2] with w = exp(i*pi/4). An element is stored as integers
(a, b, c, d) and a shared exponent k meaning (a + b w + c w^2 + d w^3) / 2^k.
Because w^4 = -1 the representation is closed under + and *, and once the
fraction is reduced (not all of a,b,c,d even when k>0) equality is syntactic.
No floating point is involved anywhere, so a successful check is a proof.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from .circuit import Circuit, Gate, angle_eighths

MAX_EXACT_QUBITS = 10
_BIG = 2 ** 40


class DOmega:
    """Scalar element of D[w]."""

    __slots__ = ("c", "k")

    def __init__(self, coeffs=(0, 0, 0, 0), k: int = 0):
        c = [int(x) for x in coeffs]
        while k > 0 and all(x % 2 == 0 for x in c):
            c = [x // 2 for x in c]
            k -= 1
        if all(x == 0 for x in c):
            k = 0
        self.c, self.k = tuple(c), k

    # w^j as a ring element
    @staticmethod
    def omega(j: int) -> "DOmega":
        j %= 8
        c = [0, 0, 0, 0]
        c[j % 4] = 1 if j < 4 else -1
        return DOmega(c)

    @staticmethod
    def inv_sqrt2() -> "DOmega":
        return DOmega((0, 1, 0, -1), 1)  # (w - w^3)/2

    def __mul__(self, o: "DOmega") -> "DOmega":
        a, b = self.c, o.c
        r = [0, 0, 0, 0]
        for i in range(4):
            for j in range(4):
                if i + j < 4:
                    r[i + j] += a[i] * b[j]
                else:
                    r[i + j - 4] -= a[i] * b[j]
        return DOmega(r, self.k + o.k)

    def __add__(self, o: "DOmega") -> "DOmega":
        k = max(self.k, o.k)
        a = [x << (k - self.k) for x in self.c]
        b = [x << (k - o.k) for x in o.c]
        return DOmega([x + y for x, y in zip(a, b)], k)

    def __neg__(self):
        return DOmega([-x for x in self.c], self.k)

    def conj(self) -> "DOmega":  # w -> w^7 = -w^3, w^2 -> -w^2, w^3 -> -w
        a, b, c, d = self.c
        return DOmega((a, -d, -c, -b), self.k)

    def __eq__(self, o):
        return isinstance(o, DOmega) and self.c == o.c and self.k == o.k

    def __hash__(self):
        return hash((self.c, self.k))

    def is_zero(self) -> bool:
        return all(x == 0 for x in self.c)

    def to_complex(self) -> complex:
        w = complex(math.cos(math.pi / 4), math.sin(math.pi / 4))
        return sum(x * w ** i for i, x in enumerate(self.c)) / 2 ** self.k

    def to_sympy(self):
        import sympy as sp
        w = (1 + sp.I) / sp.sqrt(2)
        return sp.expand(sum(x * w ** i for i, x in enumerate(self.c)) / sp.Integer(2) ** self.k)

    def omega_power(self) -> int | None:
        """If this element equals w^j, return j."""
        for j in range(8):
            if self == DOmega.omega(j):
                return j
        return None

    def __repr__(self):
        return f"DOmega({self.c}/2^{self.k})"

    def to_json(self):
        return {"coeffs": list(self.c), "k": self.k}

    @staticmethod
    def from_json(d) -> "DOmega":
        return DOmega(d["coeffs"], d["k"])


_ZERO, _ONE = DOmega(), DOmega((1, 0, 0, 0))
_IS2 = DOmega.inv_sqrt2()
_I = DOmega.omega(2)


def _diag(*entries):
    m = [[_ZERO] * len(entries) for _ in entries]
    for i, e in enumerate(entries):
        m[i][i] = e
    return m


def _ctrl(u, num_controls=1):
    d = len(u) * 2 ** num_controls
    m = [[_ONE if i == j else _ZERO for j in range(d)] for i in range(d)]
    off = d - len(u)
    for i in range(len(u)):
        for j in range(len(u)):
            m[off + i][off + j] = u[i][j]
    return m


def exact_gate_matrix(g: Gate):
    """Gate matrix over D[w] (list of lists), or None if not exactly representable.

    Uncontrolled rz(k*pi/4) is mapped to p(k*pi/4); this drops only a global phase, so
    results are always interpreted *up to global phase*.
    """
    n = g.name
    X = [[_ZERO, _ONE], [_ONE, _ZERO]]
    Y = [[_ZERO, -_I], [_I, _ZERO]]
    Z = _diag(_ONE, -_ONE)
    H = [[_IS2, _IS2], [_IS2, -_IS2]]
    if n == "id":
        return _diag(_ONE, _ONE)
    simple = {"x": X, "y": Y, "z": Z, "h": H, "s": _diag(_ONE, DOmega.omega(2)),
              "sdg": _diag(_ONE, DOmega.omega(6)), "t": _diag(_ONE, DOmega.omega(1)),
              "tdg": _diag(_ONE, DOmega.omega(7))}
    if n in simple:
        return simple[n]
    half = DOmega((1, 0, 0, 0), 1)
    if n in ("sx", "sxdg"):
        a, b = DOmega((1, 0, 1, 0), 1), DOmega((1, 0, -1, 0), 1)
        if n == "sxdg":
            a, b = b, a
        return [[a, b], [b, a]]
    if n in ("rz", "p"):
        k = angle_eighths(g.params[0])
        return None if k is None else _diag(_ONE, DOmega.omega(k))
    if n == "cp":
        k = angle_eighths(g.params[0])
        return None if k is None else _ctrl(_diag(_ONE, DOmega.omega(k)))
    if n == "crz":
        k = angle_eighths(g.params[0])
        if k is None or k % 2:
            return None
        return _ctrl(_diag(DOmega.omega(-k // 2), DOmega.omega(k // 2)))
    if n == "cx":
        return _ctrl(X)
    if n == "cy":
        return _ctrl(Y)
    if n == "cz":
        return _ctrl(Z)
    if n == "ch":
        return _ctrl(H)
    if n == "ccx":
        return _ctrl(X, 2)
    if n == "ccz":
        return _ctrl(Z, 2)
    if n == "mcx":
        return _ctrl(X, len(g.qubits) - 1)
    if n == "swap":
        m = _diag(_ONE, _ZERO, _ZERO, _ONE)
        m[1][2] = m[2][1] = _ONE
        return m
    if n == "cswap":
        sw = _diag(_ONE, _ZERO, _ZERO, _ONE)
        sw[1][2] = sw[2][1] = _ONE
        return _ctrl(sw)
    del half
    return None


def supports(circuit: Circuit) -> bool:
    return not circuit.is_symbolic and all(exact_gate_matrix(g) is not None for g in circuit.gates)


class ExactState:
    """A batch of exact vectors: 4 integer tensors of shape (2,)*n + (batch,), shared exponent k."""

    def __init__(self, comps, k: int, n: int):
        self.comps, self.k, self.n = comps, k, n

    @staticmethod
    def identity(n: int) -> "ExactState":
        d = 2 ** n
        eye = np.eye(d, dtype=np.int64).reshape((2,) * n + (d,))
        zero = np.zeros_like(eye)
        return ExactState([eye, zero.copy(), zero.copy(), zero.copy()], 0, n)

    @staticmethod
    def basis(n: int, index: int) -> "ExactState":
        v = np.zeros(2 ** n, dtype=np.int64)
        v[index] = 1
        v = v.reshape((2,) * n + (1,))
        z = np.zeros_like(v)
        return ExactState([v, z.copy(), z.copy(), z.copy()], 0, n)

    def apply(self, g: Gate) -> None:
        m = exact_gate_matrix(g)
        if m is None:
            raise ValueError(f"gate {g} is not exactly representable")
        kg = max(e.k for row in m for e in row)
        size = len(m)
        mats = [np.zeros((size, size), dtype=np.int64) for _ in range(4)]
        for i, row in enumerate(m):
            for j, e in enumerate(row):
                for t in range(4):
                    mats[t][i, j] = e.c[t] << (kg - e.k)
        nq = len(g.qubits)
        mats = [x.reshape((2,) * (2 * nq)) for x in mats]
        axes = [self.n - 1 - q for q in g.qubits]
        dtype = self.comps[0].dtype
        if dtype != object and max(int(np.abs(c).max(initial=0)) for c in self.comps) > _BIG:
            self.comps = [c.astype(object) for c in self.comps]
            mats = [x.astype(object) for x in mats]
        elif dtype == object:
            mats = [x.astype(object) for x in mats]
        new = [None] * 4
        for i in range(4):
            if not mats[i].any():
                continue
            for j in range(4):
                if not self.comps[j].any():
                    continue
                prod = np.tensordot(mats[i], self.comps[j], axes=(list(range(nq, 2 * nq)), axes))
                prod = np.moveaxis(prod, list(range(nq)), axes)
                t, sign = (i + j, 1) if i + j < 4 else (i + j - 4, -1)
                new[t] = sign * prod if new[t] is None else new[t] + sign * prod
        self.comps = [c if c is not None else np.zeros_like(self.comps[0]) for c in new]
        self.k += kg
        self._normalise()

    def _normalise(self):
        while self.k > 0 and all(not (c % 2).any() for c in self.comps):
            self.comps = [c // 2 for c in self.comps]
            self.k -= 1

    def run(self, circuit: Circuit, deadline: float | None = None) -> "ExactState":
        import time
        for g in circuit.gates:
            if deadline is not None and time.perf_counter() > deadline:
                raise TimeoutError("exact checker exceeded its time budget")
            self.apply(g)
        return self

    def matrix_entry(self, row: int, col: int) -> DOmega:
        idx = np.unravel_index(row, (2,) * self.n) if self.n else ()
        return DOmega([int(c[idx + (col,)]) for c in self.comps], self.k)

    def flat(self):
        return [c.reshape(2 ** self.n, -1) for c in self.comps]


def exact_unitary_equivalence(c1: Circuit, c2: Circuit, timeout: float | None = None) -> dict:
    """Decide U1 == e^{i phi} U2 exactly by computing M = U1 U2^dagger and testing M = lambda*I."""
    n = c1.num_qubits
    if n > MAX_EXACT_QUBITS:
        raise ValueError(f"exact checker limited to {MAX_EXACT_QUBITS} qubits")
    import time
    deadline = time.perf_counter() + timeout if timeout else None
    st = ExactState.identity(n).run(c2.inverse(), deadline).run(c1, deadline)
    comps = st.flat()
    d = 2 ** n
    diag_idx = np.arange(d)
    off = [c.copy() for c in comps]
    for o in off:
        o[diag_idx, diag_idx] = 0
    if any(o.any() for o in off):
        r, col = np.argwhere(np.any(np.stack([np.asarray(o != 0) for o in off]), axis=0))[0]
        return {"equivalent": False, "reason": "off-diagonal entry of U1*U2^dag is non-zero",
                "witness": {"row": int(r), "col": int(col), "value": st.matrix_entry(int(r), int(col)).to_json()}}
    d0 = [c[0, 0] for c in comps]
    for i in range(1, d):
        if any(c[i, i] != v for c, v in zip(comps, d0)):
            return {"equivalent": False, "reason": "diagonal of U1*U2^dag is not constant (relative phase)",
                    "witness": {"basis_index": int(i), "value": st.matrix_entry(i, i).to_json(),
                                "reference": st.matrix_entry(0, 0).to_json()}}
    lam = st.matrix_entry(0, 0)
    return {"equivalent": True, "global_phase": lam.to_json(), "omega_power": lam.omega_power()}


def exact_statevector(circuit: Circuit, basis_index: int = 0) -> list[DOmega]:
    st = ExactState.basis(circuit.num_qubits, basis_index).run(circuit)
    return [st.matrix_entry(i, 0) for i in range(2 ** circuit.num_qubits)]


def fraction_from(x) -> Fraction:  # helper for certificate encoding
    return Fraction(x)
