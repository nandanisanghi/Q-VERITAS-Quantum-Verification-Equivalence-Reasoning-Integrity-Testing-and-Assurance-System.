"""OpenQASM 2/3 and Qiskit interoperability."""
from __future__ import annotations

import math
from pathlib import Path

from .circuit import GATE_ARITY, Circuit, Gate, _fmt_param, _is_number

# Qiskit name -> IR name
_ALIASES = {"u1": "p", "u3": "u", "cnot": "cx", "toffoli": "ccx", "fredkin": "cswap", "phase": "p",
            "cphase": "cp", "cu1": "cp", "i": "id", "mcx_gray": "mcx", "mcx_recursive": "mcx",
            "mcx_vchain": "mcx", "c3x": "mcx", "c4x": "mcx"}
_DIRECT = set(GATE_ARITY) - {"mcx"}
_BASIS = ["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg", "rx", "ry", "rz", "p", "u",
          "cx", "cy", "cz", "ch", "swap", "cp", "crx", "cry", "crz", "rzz", "rxx", "ryy", "ccx", "ccz", "cswap"]


def from_qiskit(qc, name: str | None = None) -> Circuit:
    """Convert a ``qiskit.QuantumCircuit`` (final measurements allowed) into the IR."""
    from qiskit import transpile

    def convert(qc_):
        circ = Circuit(qc_.num_qubits, name=name or qc_.name or "circuit")
        circ.global_phase = float(qc_.global_phase) if _is_number(qc_.global_phase) else 0.0
        measured: dict[int, int] = {}
        for inst in qc_.data:
            op = inst.operation
            qs = [qc_.find_bit(q).index for q in inst.qubits]
            nm = _ALIASES.get(op.name, op.name)
            if nm in ("barrier", "delay"):
                continue
            if nm == "measure":
                measured[qs[0]] = qc_.find_bit(inst.clbits[0]).index
                continue
            if measured and any(q in measured for q in qs):
                raise ValueError("mid-circuit measurement is not supported; use deferred measurement")
            if nm == "mcx" or (op.name == "mcx"):
                circ.add("mcx", *qs)
                continue
            if nm not in _DIRECT:
                return None
            params = []
            for p in op.params:
                params.append(float(p) if _is_number(p) else _to_sympy(p))
            circ.add(nm, *qs, params=params)
        circ.measured = measured or None
        return circ

    out = convert(qc)
    if out is None:  # unknown gate: lower to a supported basis first
        lowered = transpile(qc, basis_gates=_BASIS + ["measure", "barrier"], optimization_level=0)
        out = convert(lowered)
        if out is None:  # pragma: no cover
            raise ValueError("could not lower circuit to the supported gate set")
    return out


def _to_sympy(param):
    import sympy as sp
    return sp.sympify(str(param).replace("π", "pi"))


def to_qiskit(circ: Circuit, measure: bool = False):
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    qc = QuantumCircuit(circ.num_qubits, circ.num_qubits if measure else 0, name=circ.name)
    symbols: dict = {}
    for g in circ.gates:
        params = []
        for p in g.params:
            if _is_number(p):
                params.append(float(p))
            else:
                import sympy as sp
                expr = p
                subs = {}
                for s in p.free_symbols:
                    symbols.setdefault(str(s), Parameter(str(s)))
                    subs[s] = s
                # build qiskit ParameterExpression from sympy via string eval
                env = {k: v for k, v in symbols.items()}
                env.update({"pi": math.pi})
                params.append(eval(str(sp.sstr(expr)), {"__builtins__": {}}, env))  # noqa: S307 - our own symbols
        if g.name == "mcx" and len(g.qubits) == 1:
            qc.x(g.qubits[0])
        elif g.name == "mcx":
            qc.mcx(list(g.qubits[:-1]), g.qubits[-1])
        elif g.name == "id":
            qc.id(g.qubits[0])
        else:
            getattr(qc, g.name)(*params, *g.qubits)
    if circ.global_phase:
        qc.global_phase = circ.global_phase
    if measure:
        qc.measure(range(circ.num_qubits), range(circ.num_qubits))
    return qc


def loads(text: str, name: str = "circuit") -> Circuit:
    """Parse OpenQASM 2 or 3 source."""
    if "OPENQASM 3" in text:
        from qiskit import qasm3
        qc = qasm3.loads(text)
    else:
        from qiskit import qasm2
        qc = qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    return from_qiskit(qc, name=name)


def load(path: str | Path) -> Circuit:
    p = Path(path)
    return loads(p.read_text(encoding="utf-8"), name=p.stem)


def dumps(circ: Circuit, measure: bool = False) -> str:
    """Serialise to OpenQASM 2.0 using only qelib1 gates (mcx lowered to ccx if needed)."""
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{circ.num_qubits}];"]
    if measure:
        lines.append(f"creg c[{circ.num_qubits}];")
    qasm_name = {"p": "u1", "u": "u3", "cp": "cu1"}
    for g in circ.gates:
        if g.is_symbolic:
            raise ValueError("cannot export symbolic circuit to OpenQASM 2")
        nm = g.name
        if nm == "mcx":
            k = len(g.qubits) - 1
            if k == 0:
                nm = "x"
            elif k == 1:
                nm = "cx"
            elif k == 2:
                nm = "ccx"
            elif k <= 4:
                nm = f"c{k}x"
            else:
                raise ValueError("mcx with >4 controls cannot be exported to qelib1")
        if nm in ("ccz",):
            a, b, c = g.qubits
            lines += [f"h q[{c}];", f"ccx q[{a}],q[{b}],q[{c}];", f"h q[{c}];"]
            continue
        if nm == "rxx" or nm == "ryy":
            nm = nm  # qelib1 in qiskit includes rxx/rzz; keep names
        nm = qasm_name.get(nm, nm)
        ps = f"({','.join(_fmt_param(p).replace('*pi', '*pi') for p in g.params)})" if g.params else ""
        args = ",".join(f"q[{q}]" for q in g.qubits)
        lines.append(f"{nm}{ps} {args};")
    if measure:
        lines.append("measure q -> c;")
    return "\n".join(lines) + "\n"


def dump(circ: Circuit, path: str | Path, measure: bool = False) -> None:
    Path(path).write_text(dumps(circ, measure), encoding="utf-8")
