"""Quantum Multiple-valued Decision Diagrams (QMDD) for scalable equivalence checking.

A matrix DD node on variable (qubit) v has four successor edges for the
quadrants (00, 01, 10, 11) of the matrix, each edge carrying a complex weight.
Nodes are hash-consed in a unique table after normalising by the largest-
magnitude weight, so structurally redundant matrices share memory. Equivalence
checking uses the alternating scheme: start from the identity and apply gates
of G1 from the left and gates of G2^dagger from the right, keeping the
intermediate diagram close to the identity.
"""
from __future__ import annotations

import time

import numpy as np

from .circuit import Circuit, to_controlled_ops

TOL = 1e-10


def _r(z: complex) -> tuple:
    return (round(z.real / TOL) if abs(z.real) > TOL else 0, round(z.imag / TOL) if abs(z.imag) > TOL else 0)


class Node:
    __slots__ = ("v", "e", "id")

    def __init__(self, v, e, nid):
        self.v, self.e, self.id = v, e, nid


class DDTimeout(Exception):
    pass


class DDPackage:
    def __init__(self, n: int, deadline: float | None = None, max_nodes: int = 2_000_000):
        self.n = n
        self.terminal = Node(-1, (), 0)
        self.unique: dict = {}
        self.mult_cache: dict = {}
        self.add_cache: dict = {}
        self._next = 1
        self.deadline = deadline
        self.max_nodes = max_nodes
        self.peak_nodes = 0

    ZERO = (0j, None)

    def _tick(self):
        if self.deadline is not None and time.perf_counter() > self.deadline:
            raise DDTimeout()
        if len(self.unique) > self.max_nodes:
            raise DDTimeout()

    # ----------------------------------------------------------- construction
    def make(self, v: int, edges) -> tuple:
        """Create a normalised node; returns an edge (weight, node)."""
        edges = [(0j, None) if abs(w) < TOL else (w, nd) for w, nd in edges]
        mags = [abs(w) for w, _ in edges]
        imax = int(np.argmax(mags))
        top = edges[imax][0]
        if abs(top) < TOL:
            return (0j, None)
        norm = tuple((w / top, nd) for w, nd in edges)
        key = (v,) + tuple((_r(w), nd.id if nd is not None else -1) for w, nd in norm)
        node = self.unique.get(key)
        if node is None:
            node = Node(v, norm, self._next)
            self._next += 1
            self.unique[key] = node
            self.peak_nodes = max(self.peak_nodes, len(self.unique))
        return (top, node)

    def identity(self) -> tuple:
        e = (1 + 0j, self.terminal)
        for v in range(self.n):
            e = self.make(v, [e, (0j, None), (0j, None), e])
        return e

    def gate(self, u: np.ndarray, target: int, controls=()) -> tuple:
        """DD for a (multi-)controlled single-qubit gate on n qubits."""
        cset = set(controls)
        # Build bottom-up. em[i][j] = DD for quadrant u_ij below current level
        # 'act' tracks the controlled branch, 'idle' tracks identity (controls not satisfied)
        ident = (1 + 0j, self.terminal)
        em = [[(complex(u[i, j]), self.terminal) for j in range(2)] for i in range(2)]
        # levels below target
        idle_below = ident
        for v in range(target):
            if v in cset:
                for i in range(2):
                    for j in range(2):
                        em[i][j] = self.make(v, [idle_below if i == j else (0j, None), (0j, None),
                                                 (0j, None), em[i][j]])
            else:
                for i in range(2):
                    for j in range(2):
                        em[i][j] = self.make(v, [em[i][j], (0j, None), (0j, None), em[i][j]])
            idle_below = self.make(v, [idle_below, (0j, None), (0j, None), idle_below])
        e = self.make(target, [em[0][0], em[0][1], em[1][0], em[1][1]])
        idle = idle_below
        idle = self.make(target, [idle, (0j, None), (0j, None), idle])
        for v in range(target + 1, self.n):
            if v in cset:
                e = self.make(v, [idle, (0j, None), (0j, None), e])
            else:
                e = self.make(v, [e, (0j, None), (0j, None), e])
            idle = self.make(v, [idle, (0j, None), (0j, None), idle])
        return e

    # ----------------------------------------------------------- arithmetic
    def add(self, a, b):
        wa, na = a
        wb, nb = b
        if na is None or abs(wa) < TOL:
            return b
        if nb is None or abs(wb) < TOL:
            return a
        if na is self.terminal and nb is self.terminal:
            w = wa + wb
            return (w, self.terminal) if abs(w) > TOL else (0j, None)
        if na.id > nb.id:
            (wa, na), (wb, nb) = (wb, nb), (wa, na)
        key = (na.id, nb.id, _r(wb / wa))
        hit = self.add_cache.get(key)
        if hit is not None:
            return (hit[0] * wa, hit[1])
        self._tick()
        v = max(na.v, nb.v)
        ea = na.e if na.v == v else None
        eb = nb.e if nb.v == v else None
        edges = []
        for i in range(4):
            x = (ea[i][0], ea[i][1]) if ea else ((1 + 0j, na) if i in (0, 3) else (0j, None))
            y = (eb[i][0] * wb / wa, eb[i][1]) if eb else (((wb / wa), nb) if i in (0, 3) else (0j, None))
            edges.append(self.add(x, y))
        res = self.make(v, edges)
        self.add_cache[key] = res
        return (res[0] * wa, res[1])

    def mul(self, a, b):
        wa, na = a
        wb, nb = b
        if na is None or nb is None or abs(wa) < TOL or abs(wb) < TOL:
            return (0j, None)
        if na is self.terminal and nb is self.terminal:
            return (wa * wb, self.terminal)
        key = (na.id, nb.id)
        hit = self.mult_cache.get(key)
        if hit is not None:
            return (hit[0] * wa * wb, hit[1])
        self._tick()
        v = max(na.v, nb.v)

        def quad(node, i):
            if node.v == v:
                return node.e[i]
            return (1 + 0j, node) if i in (0, 3) else (0j, None)

        edges = []
        for i in range(2):
            for j in range(2):
                acc = (0j, None)
                for k in range(2):
                    acc = self.add(acc, self.mul(quad(na, 2 * i + k), quad(nb, 2 * k + j)))
                edges.append(acc)
        res = self.make(v, edges)
        self.mult_cache[key] = res
        return (res[0] * wa * wb, res[1])

    def size(self, e) -> int:
        seen = set()
        stack = [e[1]]
        while stack:
            nd = stack.pop()
            if nd is None or nd.id in seen:
                continue
            seen.add(nd.id)
            stack.extend(x[1] for x in nd.e)
        return len(seen)

    def to_matrix(self, e) -> np.ndarray:
        d = 2 ** self.n

        def rec(edge, level):
            w, nd = edge
            size = 2 ** (level + 1)
            if nd is None or abs(w) < TOL:
                return np.zeros((size, size), dtype=complex)
            if nd is self.terminal:
                return w * np.eye(size, dtype=complex) if level >= 0 else np.array([[w]])
            if nd.v < level:  # skipped level = identity
                sub = rec(edge, level - 1)
                return np.kron(np.eye(2), sub)
            blocks = [rec(nd.e[i], level - 1) for i in range(4)]
            return w * np.block([[blocks[0], blocks[1]], [blocks[2], blocks[3]]])

        if e[1] is None:
            return np.zeros((d, d), dtype=complex)
        return rec(e, self.n - 1)

    def column(self, e, index: int) -> np.ndarray:
        return self.to_matrix(e)[:, index]


def _is_identity(node, memo) -> bool:
    if node.v == -1:
        return True
    if node.id in memo:
        return memo[node.id]
    (w0, n0), (w1, n1), (w2, n2), (w3, n3) = node.e
    ok = (n1 is None or abs(w1) < 1e-8) and (n2 is None or abs(w2) < 1e-8) \
        and n0 is not None and n3 is not None and abs(w0 - 1) < 1e-8 and abs(w3 - 1) < 1e-8 \
        and _is_identity(n0, memo) and _is_identity(n3, memo)
    memo[node.id] = ok
    return ok


def _ops(circuit: Circuit, dagger: bool = False):
    ops = to_controlled_ops(circuit)
    if dagger:
        ops = [type(o)(o.matrix_key, o.target, o.controls, o.matrix.conj().T) for o in reversed(ops)]
    return ops


def dd_equivalence(c1: Circuit, c2: Circuit, timeout: float = 30.0) -> dict:
    """Check U1 == e^{i phi} U2 with the alternating QMDD scheme."""
    if c1.num_qubits != c2.num_qubits:
        return {"equivalent": False, "reason": "different number of qubits"}
    if c1.is_symbolic or c2.is_symbolic:
        raise ValueError("DD checker needs numeric parameters")
    n = c1.num_qubits
    pkg = DDPackage(n, deadline=time.perf_counter() + timeout)
    ops1, ops2 = _ops(c1), _ops(c2)
    e = pkg.identity()
    i = j = 0
    ratio = max(1, len(ops1)) / max(1, len(ops2))
    while i < len(ops1) or j < len(ops2):
        # G1 from the left, G2^dagger from the right: E <- g1 * E * g2^dagger
        if i < len(ops1) and (j >= len(ops2) or i <= j * ratio):
            o = ops1[i]
            e = pkg.mul(pkg.gate(o.matrix, o.target, o.controls), e)
            i += 1
        else:
            o = ops2[j]
            e = pkg.mul(e, pkg.gate(o.matrix.conj().T, o.target, o.controls))
            j += 1
        if len(pkg.unique) > 200_000:  # garbage-collect caches
            pkg.mult_cache.clear()
            pkg.add_cache.clear()
    # result should be lambda * I
    w, node = e
    is_id = node is not None and abs(abs(w) - 1) < 1e-7 and _is_identity(node, {})
    out = {"equivalent": bool(is_id), "dd_nodes_final": pkg.size(e), "dd_nodes_peak": pkg.peak_nodes}
    if is_id:
        out["global_phase"] = [w.real, w.imag]
    else:
        out["reason"] = "U1*U2^dag is not a multiple of the identity"
        if n <= 12:
            m = pkg.to_matrix(e)
            diff = m - (m[0, 0] if abs(abs(m[0, 0]) - 1) < 1e-6 else 1) * np.eye(2 ** n)
            col = int(np.argmax(np.linalg.norm(diff, axis=0)))
            out["witness"] = {"basis_index": col, "deviation": float(np.linalg.norm(diff[:, col]))}
    return out
