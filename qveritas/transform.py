"""Transformation verification (translation validation of compiler passes).

A pass pipeline is executed one pass at a time; every intermediate circuit is checked
for equivalence with its predecessor, so a semantic bug is pinned to the exact pass
(and, for certified rewrites, the exact rewrite step) that introduced it.
"""
from __future__ import annotations


import time

from . import rewrite
from .certificate import check_certificate, make_certificate
from .circuit import Circuit
from .equivalence import EQUIVALENT, NOT_EQUIVALENT, check_equivalence

AVAILABLE_PASSES = {
    "rewrite": "Q-VERITAS certified peephole optimiser (emits rewrite-chain proofs)",
    "rewrite:bug=<name>": "optimiser with an injected bug: " + ", ".join(rewrite.BUGS),
    "decompose": "expand swap/ccx/cswap/ccz into Clifford+T over {h, t, tdg, cx}",
    "flip_cx": "rewrite cx(a,b) as (H x H) cx(b,a) (H x H)",
    "qiskit:O0..O3": "Qiskit transpile() to basis {rz, sx, x, cx} at the given optimisation level",
    "qiskit-pass:<Name>": "a single Qiskit transpiler pass, e.g. CommutativeCancellation",
}


def _toffoli(c: Circuit, a: int, b: int, t: int):
    c.h(t).cx(b, t).tdg(t).cx(a, t).t(t).cx(b, t).tdg(t).cx(a, t).t(b).t(t).h(t).cx(a, b).t(a).tdg(b).cx(a, b)


def decompose(circuit: Circuit) -> Circuit:
    out = Circuit(circuit.num_qubits, name=f"{circuit.name}_dec")
    for g in circuit.gates:
        q = g.qubits
        if g.name == "swap":
            out.cx(q[0], q[1]).cx(q[1], q[0]).cx(q[0], q[1])
        elif g.name == "ccx":
            _toffoli(out, *q)
        elif g.name == "ccz":
            out.h(q[2])
            _toffoli(out, *q)
            out.h(q[2])
        elif g.name == "cswap":
            out.cx(q[2], q[1])
            _toffoli(out, q[0], q[1], q[2])
            out.cx(q[2], q[1])
        else:
            out.append(g)
    return out


def flip_cx(circuit: Circuit) -> Circuit:
    out = Circuit(circuit.num_qubits, name=f"{circuit.name}_flip")
    for g in circuit.gates:
        if g.name == "cx":
            a, b = g.qubits
            out.h(a).h(b).cx(b, a).h(a).h(b)
        else:
            out.append(g)
    return out


def run_pass(name: str, circuit: Circuit) -> tuple[Circuit, list | None]:
    """Apply a named pass. Returns (new circuit, rewrite trace or None)."""
    if name == "rewrite":
        return rewrite.optimise(circuit)
    if name.startswith("rewrite:bug="):
        bug = name.split("=", 1)[1]
        if bug not in rewrite.BUGS:
            raise ValueError(f"unknown bug '{bug}'")
        return rewrite.optimise(circuit, bug=bug)
    if name == "decompose":
        return decompose(circuit), None
    if name == "flip_cx":
        return flip_cx(circuit), None
    from .qasm import from_qiskit, to_qiskit
    if name.startswith("qiskit:"):
        from qiskit import transpile
        lvl = int(name.split(":", 1)[1].lstrip("Oo"))
        qc = transpile(to_qiskit(circuit), basis_gates=["rz", "sx", "x", "cx"], optimization_level=lvl, seed_transpiler=7)
        return _undo_layout(from_qiskit(qc, name=f"{circuit.name}_O{lvl}"), qc, circuit.num_qubits), None
    if name.startswith("qiskit-pass:"):
        from qiskit.transpiler import PassManager
        from qiskit.transpiler import passes as qpasses
        pname = name.split(":", 1)[1]
        pm = PassManager([getattr(qpasses, pname)()])
        return from_qiskit(pm.run(to_qiskit(circuit)), name=f"{circuit.name}_{pname}"), None
    raise ValueError(f"unknown pass '{name}'")


def _undo_layout(c: Circuit, qc, n: int) -> Circuit:
    """Transpilation may permute qubits; map them back so semantics are comparable."""
    layout = getattr(qc, "layout", None)
    if layout is None or c.num_qubits != n:
        return c
    try:
        final = layout.final_index_layout()
    except Exception:
        return c
    if list(final) == list(range(n)):
        return c
    inv = {phys: virt for virt, phys in enumerate(final)}
    out = Circuit(n, [g.remap(inv) for g in c.gates], c.name, c.global_phase)
    return out


def verify_pipeline(circuit: Circuit, passes: list[str], certify: bool = True, timeout: float = 30.0) -> dict:
    stages = []
    current = circuit
    first_failure = None
    t_all = time.perf_counter()
    for idx, pname in enumerate(passes):
        t0 = time.perf_counter()
        try:
            new, trace = run_pass(pname, current)
        except Exception as exc:
            stages.append({"pass": pname, "status": "error", "message": f"{type(exc).__name__}: {exc}"})
            break
        t_pass = time.perf_counter() - t0
        res = check_equivalence(current, new, timeout=timeout)
        stage = {"pass": pname, "index": idx, "gates_before": len(current), "gates_after": len(new),
                 "depth_before": current.depth(), "depth_after": new.depth(), "pass_time": round(t_pass, 6),
                 "verdict": res.verdict, "method": res.method, "evidence": res.evidence,
                 "verify_time": round(res.time, 6), "counterexample": res.counterexample,
                 "localization": res.localization}
        if trace is not None:
            replay = rewrite.replay(current, trace, new)
            stage["rewrite_steps"] = len(trace)
            stage["proof_replay"] = replay
            if not replay["valid"] and "failed_step" in replay:
                stage["faulty_rewrite"] = replay["step"]
        if certify and res.verdict in (EQUIVALENT, NOT_EQUIVALENT):
            cert = make_certificate(current, new, res,
                                    trace if (trace is not None and res.verdict == EQUIVALENT and
                                              stage.get("proof_replay", {}).get("valid")) else None)
            chk = check_certificate(cert)
            stage["certificate"] = {"kind": cert["evidence"]["kind"], "formal": cert["evidence"]["formal"],
                                    "valid": chk["valid"], "reason": chk.get("reason")}
            stage["_certificate"] = cert
        stages.append(stage)
        if res.verdict == NOT_EQUIVALENT and first_failure is None:
            first_failure = idx
        current = new
    end = check_equivalence(circuit, current, timeout=timeout)
    return {"input": circuit.summary(), "output": current.summary(), "passes": passes, "stages": stages,
            "first_failing_pass": passes[first_failure] if first_failure is not None else None,
            "end_to_end": end.to_dict(), "time": round(time.perf_counter() - t_all, 6),
            "gate_reduction": (1 - len(current) / len(circuit)) if len(circuit) else 0.0,
            "final_circuit": current}


