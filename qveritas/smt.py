"""SMT-based verification with Z3.

1. Classical-function verification of reversible circuits (X/CX/CCX/MCX/SWAP/CSWAP):
   the circuit is encoded as Boolean formulas and checked against a register-level
   arithmetic specification for *all* 2^n inputs at once.
2. Phase-polynomial equivalence of {CNOT, X, SWAP, Rz(k*pi/4), T, S, Z, CZ, CCZ} circuits:
   such a circuit maps |x> -> w^{f(x)} |A x + b>. Two circuits are equal up to global
   phase iff the affine maps agree and f1(x) - f2(x) is constant mod 8, which Z3 decides.
3. A safe arithmetic expression language for specifications (parsed with ``ast``),
   evaluated both on Python integers and on Z3 bit-vectors.
"""
from __future__ import annotations

import ast
import hashlib
import time

import z3

from .circuit import Circuit, angle_eighths

# =========================================================================
# Expression DSL
# =========================================================================
_BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Mod: "%", ast.BitXor: "^", ast.BitAnd: "&",
           ast.BitOr: "|", ast.LShift: "<<", ast.RShift: ">>", ast.Pow: "**", ast.FloorDiv: "//"}
_CMPOPS = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}


class ExprError(ValueError):
    pass


def parse_expr(src: str, names: set[str]) -> ast.AST:
    try:
        tree = ast.parse(src, mode="eval").body
    except SyntaxError as exc:
        raise ExprError(f"syntax error in '{src}': {exc.msg}") from None

    def check(node):
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BINOPS:
                raise ExprError(f"operator {type(node.op).__name__} not allowed")
            if isinstance(node.op, (ast.Pow,)) and not isinstance(node.right, ast.Constant):
                raise ExprError("exponent must be a constant")
            if isinstance(node.op, (ast.Mod, ast.FloorDiv)) and not (
                    isinstance(node.right, ast.Constant) or _const_pow(node.right)):
                raise ExprError("% and // require a constant positive right operand")
            check(node.left), check(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.Invert, ast.Not)):
            check(node.operand)
        elif isinstance(node, ast.Compare):
            if any(type(o) not in _CMPOPS for o in node.ops):
                raise ExprError("comparison not allowed")
            check(node.left)
            for c in node.comparators:
                check(c)
        elif isinstance(node, ast.BoolOp):
            for v in node.values:
                check(v)
        elif isinstance(node, ast.IfExp):
            check(node.test), check(node.body), check(node.orelse)
        elif isinstance(node, ast.Name):
            if node.id not in names:
                raise ExprError(f"unknown name '{node.id}' (known: {sorted(names)})")
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, bool)):
                raise ExprError("only integer constants allowed")
        else:
            raise ExprError(f"construct {type(node).__name__} not allowed")

    check(tree)
    return tree


def _const_pow(node) -> bool:
    return isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and \
        isinstance(node.left, ast.Constant) and isinstance(node.right, ast.Constant)


def eval_int(tree: ast.AST, env: dict[str, int]) -> int:
    def ev(n):
        if isinstance(n, ast.Constant):
            return int(n.value)
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else (~v if isinstance(n.op, ast.Invert) else int(not v))
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            return {"+": a + b, "-": a - b, "*": a * b, "^": a ^ b, "&": a & b, "|": a | b,
                    "<<": a << b if b < 4096 else 0, ">>": a >> b, "**": a ** b if b < 64 else 0,
                    "%": a % b if b else 0, "//": a // b if b else 0}[_BINOPS[type(n.op)]]
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for op, c in zip(n.ops, n.comparators):
                right = ev(c)
                if not {"==": left == right, "!=": left != right, "<": left < right, "<=": left <= right,
                        ">": left > right, ">=": left >= right}[_CMPOPS[type(op)]]:
                    return 0
                left = right
            return 1
        if isinstance(n, ast.BoolOp):
            vals = [ev(v) for v in n.values]
            return int(all(vals)) if isinstance(n.op, ast.And) else int(any(vals))
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        raise ExprError("bad node")  # pragma: no cover

    return ev(tree)


def eval_z3(tree: ast.AST, env: dict[str, z3.BitVecRef], width: int) -> z3.BitVecRef:
    one, zero = z3.BitVecVal(1, width), z3.BitVecVal(0, width)

    def b2v(b):
        return z3.If(b, one, zero)

    def ev(n):
        if isinstance(n, ast.Constant):
            return z3.BitVecVal(int(n.value), width)
        if isinstance(n, ast.Name):
            return env[n.id]
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.Invert):
                return ~v
            return b2v(v == zero)
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            op = _BINOPS[type(n.op)]
            if op == "**":
                k = int(n.right.value)
                r = one
                for _ in range(k):
                    r = r * a
                return r
            return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "^": lambda: a ^ b,
                    "&": lambda: a & b, "|": lambda: a | b, "<<": lambda: a << b, ">>": lambda: a >> b,
                    "%": lambda: a % b, "//": lambda: z3.If(a >= 0, z3.UDiv(a, b), -z3.UDiv(-a - 1, b) - 1)}[op]()
        if isinstance(n, ast.Compare):
            conds = []
            left = ev(n.left)
            for op, c in zip(n.ops, n.comparators):
                right = ev(c)
                conds.append({"==": left == right, "!=": left != right, "<": left < right, "<=": left <= right,
                              ">": left > right, ">=": left >= right}[_CMPOPS[type(op)]])
                left = right
            return b2v(z3.And(*conds))
        if isinstance(n, ast.BoolOp):
            vals = [ev(v) != zero for v in n.values]
            return b2v(z3.And(*vals) if isinstance(n.op, ast.And) else z3.Or(*vals))
        if isinstance(n, ast.IfExp):
            return z3.If(ev(n.test) != zero, ev(n.body), ev(n.orelse))
        raise ExprError("bad node")  # pragma: no cover

    return ev(tree)


# =========================================================================
# Reversible circuits vs classical specification
# =========================================================================
def reversible_formulas(circuit: Circuit, inputs: list) -> list:
    """Symbolically execute a reversible circuit on Boolean inputs."""
    s = list(inputs)
    for g in circuit.gates:
        q = g.qubits
        if g.name == "x":
            s[q[0]] = z3.Not(s[q[0]])
        elif g.name == "cx":
            s[q[1]] = z3.Xor(s[q[1]], s[q[0]])
        elif g.name == "ccx":
            s[q[2]] = z3.Xor(s[q[2]], z3.And(s[q[0]], s[q[1]]))
        elif g.name == "mcx":
            s[q[-1]] = z3.Xor(s[q[-1]], z3.And(*[s[c] for c in q[:-1]])) if len(q) > 1 else z3.Not(s[q[-1]])
        elif g.name == "swap":
            s[q[0]], s[q[1]] = s[q[1]], s[q[0]]
        elif g.name == "cswap":
            c, a, b = q
            s[a], s[b] = z3.If(s[c], s[b], s[a]), z3.If(s[c], s[a], s[b])
        elif g.name == "id":
            pass
        else:
            raise ValueError(f"gate {g.name} is not classical-reversible")
    return s


def _bits_to_bv(bits: list, width: int):
    if not bits:
        return z3.BitVecVal(0, width)
    terms = [z3.If(b, z3.BitVecVal(1 << i, width), z3.BitVecVal(0, width)) for i, b in enumerate(bits)]
    return z3.simplify(sum(terms[1:], terms[0])) if len(terms) > 1 else terms[0]


def verify_classical_function(circuit: Circuit, registers: dict[str, list[int]], mapping: dict[str, str],
                              ancillas: list[int] | None = None, precondition: str | None = None,
                              timeout_ms: int = 60_000) -> dict:
    """Prove that for every input satisfying the precondition (ancillas = 0), each register
    ``r`` in ``mapping`` ends holding ``mapping[r]`` evaluated on the *input* register values,
    registers not in the mapping are unchanged, and ancillas return to 0."""
    n = circuit.num_qubits
    ancillas = list(ancillas or [])
    names = set(registers)
    total = sum(len(v) for v in registers.values())
    width = max(2 * total + 8, 16)
    xs = [z3.Bool(f"q{i}") for i in range(n)]
    out = reversible_formulas(circuit, xs)
    env_in = {r: _bits_to_bv([xs[q] for q in qs], width) for r, qs in registers.items()}
    assumptions = [z3.Not(xs[a]) for a in ancillas]
    if precondition:
        pre = parse_expr(precondition, names)
        assumptions.append(eval_z3(pre, env_in, width) != 0)
    obligations = []
    covered = set(ancillas)
    for r, qs in registers.items():
        covered |= set(qs)
        w = len(qs)
        out_bv = _bits_to_bv([out[q] for q in qs], width)
        if r in mapping:
            expr = eval_z3(parse_expr(mapping[r], names), env_in, width)
            target = z3.Extract(w - 1, 0, expr) if w < width else expr
            obligations.append((r, z3.Extract(w - 1, 0, out_bv) == target))
        else:
            obligations.append((r, out_bv == env_in[r]))
    for a in ancillas:
        obligations.append((f"ancilla q{a}", z3.Not(out[a])))
    for q in range(n):  # qubits outside every register must be untouched
        if q not in covered:
            obligations.append((f"q{q}", out[q] == xs[q]))
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(*assumptions)
    claim = z3.And(*[o for _, o in obligations])
    solver.add(z3.Not(claim))
    t0 = time.perf_counter()
    res = solver.check()
    elapsed = time.perf_counter() - t0
    smt2 = canonical_smt2(solver.to_smt2())
    result = {"method": "smt-reversible", "solver_result": str(res), "time": elapsed,
              "smt2_sha256": hashlib.sha256(smt2.encode()).hexdigest(), "smt2": smt2}
    if res == z3.unsat:
        result["holds"] = True
    elif res == z3.sat:
        m = solver.model()
        bits = [bool(z3.is_true(m.eval(x, model_completion=True))) for x in xs]
        basis = sum(1 << i for i, b in enumerate(bits) if b)
        inputs = {r: sum(1 << i for i, q in enumerate(qs) if bits[q]) for r, qs in registers.items()}
        failing = [name for name, o in obligations if z3.is_false(m.eval(o, model_completion=True))]
        result.update(holds=False, counterexample={"basis_input": format(basis, f"0{n}b"),
                                                   "register_inputs": inputs, "violated": failing})
    else:
        result["holds"] = None
    return result


# =========================================================================
# Phase polynomials
# =========================================================================
def phase_polynomial(circuit: Circuit):
    """Return (rows, consts, terms) where qubit q ends as parity(rows[q] & x) ^ consts[q] and the
    phase is w^{sum_k c_k * parity(mask_k & x ^ b_k)}; terms maps (mask, b) -> c mod 8."""
    n = circuit.num_qubits
    rows = [1 << q for q in range(n)]
    consts = [0] * n
    terms: dict[tuple[int, int], int] = {}

    def add_phase(mask, b, k):
        key = (mask, b)
        terms[key] = (terms.get(key, 0) + k) % 8

    for g in circuit.gates:
        q = g.qubits
        nm = g.name
        if nm == "id":
            continue
        if nm == "x":
            consts[q[0]] ^= 1
        elif nm == "cx":
            rows[q[1]] ^= rows[q[0]]
            consts[q[1]] ^= consts[q[0]]
        elif nm == "swap":
            a, b = q
            rows[a], rows[b] = rows[b], rows[a]
            consts[a], consts[b] = consts[b], consts[a]
        elif nm in ("z", "s", "sdg", "t", "tdg", "rz", "p"):
            k = {"z": 4, "s": 2, "sdg": 6, "t": 1, "tdg": 7}.get(nm)
            if k is None:
                k = angle_eighths(g.params[0])
                if k is None:
                    raise ValueError("non-Clifford+T angle")
            add_phase(rows[q[0]], consts[q[0]], k)
        elif nm == "cz":  # (-1)^{ab} = w^{4ab}, ab = (a + b - (a^b))/2 -> 2a + 2b - 2(a^b)
            a, b = q
            add_phase(rows[a], consts[a], 2)
            add_phase(rows[b], consts[b], 2)
            add_phase(rows[a] ^ rows[b], consts[a] ^ consts[b], 6)
        elif nm == "ccz":  # 4abc = a+b+c - (a^b) - (a^c) - (b^c) + (a^b^c)
            a, b, c = q
            for qs, sign in (((a,), 1), ((b,), 1), ((c,), 1), ((a, b), -1), ((a, c), -1), ((b, c), -1),
                             ((a, b, c), 1)):
                m, bb = 0, 0
                for x in qs:
                    m ^= rows[x]
                    bb ^= consts[x]
                add_phase(m, bb, sign % 8)
        else:
            raise ValueError(f"gate {nm} not in phase-polynomial fragment")
    return rows, consts, {k: v for k, v in terms.items() if v}


def phase_polynomial_equivalence(c1: Circuit, c2: Circuit, timeout_ms: int = 60_000) -> dict:
    n = c1.num_qubits
    r1, b1, t1 = phase_polynomial(c1)
    r2, b2, t2 = phase_polynomial(c2)
    if r1 != r2 or b1 != b2:
        q = next(i for i in range(n) if r1[i] != r2[i] or b1[i] != b2[i])
        # find a basis input where outputs differ on qubit q
        diff_mask, diff_b = r1[q] ^ r2[q], b1[q] ^ b2[q]
        x = 0 if diff_b else (diff_mask & -diff_mask)
        return {"method": "smt-phase-polynomial", "equivalent": False,
                "reason": f"linear/affine reversible parts differ on output qubit {q}",
                "counterexample": {"basis_input": format(x, f"0{n}b")}}
    xs = [z3.Bool(f"x{i}") for i in range(n)]

    def par(mask, b):
        lits = [xs[i] for i in range(n) if mask >> i & 1]
        if not lits:
            return z3.BoolVal(bool(b))
        e = lits[0]
        for lt in lits[1:]:
            e = z3.Xor(e, lt)
        return z3.Not(e) if b else e

    def poly(terms):
        acc = z3.BitVecVal(0, 3)
        for (mask, b), k in terms.items():
            acc = acc + z3.If(par(mask, b), z3.BitVecVal(k, 3), z3.BitVecVal(0, 3))
        return acc

    def poly_const(terms):  # value at x = 0
        return sum(k for (mask, b), k in terms.items() if b) % 8

    delta0 = (poly_const(t1) - poly_const(t2)) % 8
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(poly(t1) - poly(t2) != z3.BitVecVal(delta0, 3))
    t0 = time.perf_counter()
    res = solver.check()
    smt2 = canonical_smt2(solver.to_smt2())
    out = {"method": "smt-phase-polynomial", "solver_result": str(res), "time": time.perf_counter() - t0,
           "smt2": smt2, "smt2_sha256": hashlib.sha256(smt2.encode()).hexdigest(),
           "num_terms": [len(t1), len(t2)]}
    if res == z3.unsat:
        out.update(equivalent=True, global_phase_omega_power=delta0)
    elif res == z3.sat:
        m = solver.model()
        x = sum(1 << i for i in range(n) if z3.is_true(m.eval(xs[i], model_completion=True)))
        out.update(equivalent=False, reason="relative phase differs between basis inputs",
                   counterexample={"basis_input": format(x, f"0{n}b"), "reference_input": "0" * n})
    else:
        out["equivalent"] = None
    return out


def canonical_smt2(smt2: str) -> str:
    """Rename Z3's let-bound names ($x13, ?x46, a!2), which depend on internal AST ids, to
    sequential names in order of first appearance, so equal queries compare equal as text."""
    import re
    names: dict[str, str] = {}

    def sub(m):
        tok = m.group(0)
        if tok not in names:
            names[tok] = f"{tok[0] if tok[0] in '$?' else 'a'}v{len(names)}"
        return names[tok]
    return re.sub(r"[$?]x\d+|a!\d+", sub, smt2)


def check_smt2(smt2: str, timeout_ms: int = 60_000) -> str:
    """Re-run a stored SMT-LIB2 script (used by the certificate checker)."""
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.from_string(smt2)
    return str(s.check())


def injectivity_witness(registers: dict[str, list[int]], mapping: dict[str, str],
                        precondition: str | None = None) -> dict | None:
    """Spec check: is the register-level map injective (and so implementable reversibly)?"""
    names = set(registers)
    total = sum(len(v) for v in registers.values())
    width = max(2 * total + 8, 16)
    a = {r: z3.BitVec(f"a_{r}", width) for r in registers}
    b = {r: z3.BitVec(f"b_{r}", width) for r in registers}
    s = z3.Solver()
    s.set("timeout", 20_000)
    for r, qs in registers.items():
        s.add(z3.ULT(a[r], 1 << len(qs)), z3.ULT(b[r], 1 << len(qs)))
    if precondition:
        pre = parse_expr(precondition, names)
        s.add(eval_z3(pre, a, width) != 0, eval_z3(pre, b, width) != 0)
    s.add(z3.Or(*[a[r] != b[r] for r in registers]))
    for r, qs in registers.items():
        w = len(qs)
        fa = eval_z3(parse_expr(mapping[r], names), a, width) if r in mapping else a[r]
        fb = eval_z3(parse_expr(mapping[r], names), b, width) if r in mapping else b[r]
        s.add(z3.Extract(w - 1, 0, fa) == z3.Extract(w - 1, 0, fb))
    if s.check() == z3.sat:
        m = s.model()
        return {"input_a": {r: m.eval(a[r]).as_long() for r in registers},
                "input_b": {r: m.eval(b[r]).as_long() for r in registers}}
    return None
