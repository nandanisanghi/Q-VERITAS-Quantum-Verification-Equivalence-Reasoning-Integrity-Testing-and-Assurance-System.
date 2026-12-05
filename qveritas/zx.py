"""ZX-calculus equivalence (PyZX): sound but incomplete - proves equivalence or says 'unknown'."""
from __future__ import annotations

import time

from .circuit import Circuit
from .qasm import dumps


def available() -> bool:
    try:
        import pyzx  # noqa: F401
        return True
    except ImportError:  # pragma: no cover
        return False


def zx_equivalence(c1: Circuit, c2: Circuit) -> dict:
    import pyzx as zx

    t0 = time.perf_counter()
    try:
        z1 = zx.Circuit.from_qasm(_pyzx_qasm(c1))
        z2 = zx.Circuit.from_qasm(_pyzx_qasm(c2))
    except Exception as exc:  # unsupported gate in PyZX's parser
        return {"method": "zx", "equivalent": None, "reason": f"pyzx could not parse circuit: {exc}"}
    g = z1.adjoint()
    g.add_circuit(z2)
    graph = g.to_graph()
    v_before = graph.num_vertices()
    zx.simplify.full_reduce(graph, quiet=True)
    v_after = graph.num_vertices()
    proved = _is_identity_graph(graph, c1.num_qubits)
    return {"method": "zx", "equivalent": True if proved else None,
            "reason": None if proved else "full_reduce did not reach the identity (inconclusive)",
            "zx_vertices_before": v_before, "zx_vertices_after": v_after, "time": time.perf_counter() - t0}


def _is_identity_graph(graph, n: int) -> bool:
    from pyzx.utils import EdgeType
    if graph.num_vertices() != 2 * n:
        return False
    inputs, outputs = list(graph.inputs()), list(graph.outputs())
    for i, o in zip(inputs, outputs):
        if not graph.connected(i, o) or graph.edge_type(graph.edge(i, o)) != EdgeType.SIMPLE:
            return False
    return True


def _pyzx_qasm(c: Circuit) -> str:
    # lower controlled-phase exactly, then map u1 -> rz (differs only by a global phase)
    low = Circuit(c.num_qubits, name=c.name)
    for g in c.gates:
        if g.name == "cp":
            a, b = g.qubits
            t = float(g.params[0])
            low.p(t / 2, a).cx(a, b).p(-t / 2, b).cx(a, b).p(t / 2, b)
        elif g.name == "mcx" and len(g.qubits) > 3:
            raise ValueError("mcx with >2 controls not supported by pyzx")
        else:
            low.append(g)
    return dumps(low).replace("u1(", "rz(")
