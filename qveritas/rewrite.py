"""Certified peephole optimiser.

Every optimisation step is recorded as a rewrite from a small trusted rule base
(cancel / merge / remove), together with the positions it acted on. The resulting
trace *is* a proof certificate: :func:`replay` re-checks each step's side
conditions (including that every gate the rewrite moves across commutes, by the
trusted commutation predicate) and confirms that the chain ends at the claimed
circuit. Optional deliberately unsound rules reproduce classic compiler bugs, to
generate incorrect transformations for benchmarking.
"""
from __future__ import annotations

import math

from .circuit import DIAGONAL, Circuit, Gate, angle_eighths

X_TYPE = {"x", "rx", "sx", "sxdg"}
CTRL_X = {"cx", "ccx", "mcx"}
PHASE_FAMILY = {"z": 4, "s": 2, "sdg": 6, "t": 1, "tdg": 7}
ROT = {"rx", "ry", "rz", "p", "crz", "cp", "rzz", "rxx", "ryy", "crx", "cry"}
SYMMETRIC = {"cz", "swap", "ccz", "cp", "rzz", "rxx", "ryy"}
TWO_PI = 2 * math.pi

BUGS = {
    "commute_z_through_cx_target": "treats a diagonal gate on a CNOT target as commuting with the CNOT",
    "merge_rotation_sign": "merges rz(a) rz(b) into rz(a - b)",
    "cancel_flipped_cx": "cancels cx(a,b) against cx(b,a)",
    "drop_small_angle": "removes rotations with |angle| < 0.2 as if they were identity",
}


def _ctrl_target(g: Gate):
    if g.name in CTRL_X:
        return set(g.qubits[:-1]), g.qubits[-1]
    return None


def commutes(a: Gate, b: Gate, bug: str | None = None) -> bool:
    """Trusted (sound, incomplete) commutation predicate."""
    if not set(a.qubits) & set(b.qubits):
        return True
    if a.name in DIAGONAL and b.name in DIAGONAL:
        return True
    for g, h in ((a, b), (b, a)):
        ct = _ctrl_target(g)
        if ct is None:
            continue
        ctrls, tgt = ct
        if h.name in DIAGONAL and set(h.qubits) <= ctrls:
            return True
        if h.name in X_TYPE and h.qubits[0] == tgt:
            return True
        if bug == "commute_z_through_cx_target" and h.name in DIAGONAL and len(h.qubits) == 1 and h.qubits[0] == tgt:
            return True
        cth = _ctrl_target(h)
        if cth is not None and tgt not in cth[0] and cth[1] not in ctrls:
            return True
    return False


def _canon(g: Gate) -> tuple:
    qs = tuple(sorted(g.qubits)) if g.name in SYMMETRIC else g.qubits
    if g.name in ("ccx", "mcx"):
        qs = tuple(sorted(g.qubits[:-1])) + (g.qubits[-1],)
    return g.name, qs


def is_inverse_pair(a: Gate, b: Gate, bug: str | None = None) -> bool:
    if a.is_symbolic or b.is_symbolic:
        return False
    if a.name in ROT or a.name == "u":
        return False  # handled by merge
    inv = a.inverse()
    if _canon(inv) == _canon(b):
        return True
    if bug == "cancel_flipped_cx" and a.name == "cx" and b.name == "cx" and a.qubits == b.qubits[::-1]:
        return True
    return False


def merged(a: Gate, b: Gate, bug: str | None = None) -> Gate | None | str:
    """Merge two gates on the same qubits. Returns the gate, 'identity', or None if not mergeable."""
    if _canon(a)[1] != _canon(b)[1]:
        return None
    if a.name in PHASE_FAMILY or a.name == "p":
        if b.name in PHASE_FAMILY or b.name == "p":
            if len(a.qubits) != 1:
                return None
            ang = _phase_angle(a) + _phase_angle(b)
            return _phase_gate(ang, a.qubits[0])
    if a.name == b.name and a.name in ROT and _canon(a) == _canon(b):
        if bug == "merge_rotation_sign" and a.name == "rz":
            ang = a.params[0] - b.params[0]
        else:
            ang = a.params[0] + b.params[0]
        if not getattr(ang, "free_symbols", None):
            ang = float(ang)
            period = 4 * math.pi if a.name in ("crz", "crx", "cry") else TWO_PI
            r = math.remainder(ang, period)
            if abs(r) < 1e-12:
                return "identity"
            ang = r
        return Gate(a.name, a.qubits, (ang,))
    return None


def _phase_angle(g: Gate) -> float:
    if g.name in PHASE_FAMILY:
        return PHASE_FAMILY[g.name] * math.pi / 4
    return float(g.params[0])


def _phase_gate(angle: float, q: int):
    r = math.remainder(angle, TWO_PI)
    if abs(r) < 1e-12:
        return "identity"
    k = angle_eighths(r)
    names = {4: "z", 2: "s", 6: "sdg", 1: "t", 7: "tdg"}
    if k in names:
        return Gate(names[k], (q,))
    return Gate("p", (q,), (r,))


def is_identity_gate(g: Gate, bug: str | None = None) -> bool:
    if g.name == "id":
        return True
    if g.name in ROT and not g.is_symbolic:
        period = 4 * math.pi if g.name in ("crz", "crx", "cry") else TWO_PI
        if abs(math.remainder(float(g.params[0]), period)) < 1e-12:
            return True
        if bug == "drop_small_angle" and abs(float(g.params[0])) < 0.2:
            return True
    return False


# ---------------------------------------------------------------------------
def _path_clear(gates, i, j, bug=None) -> bool:
    gi = gates[i]
    return all(commutes(gi, gates[k], bug) for k in range(i + 1, j))


def optimise(circuit: Circuit, bug: str | None = None, max_rounds: int = 50) -> tuple[Circuit, list[dict]]:
    """Return (optimised circuit, rewrite trace)."""
    gates = list(circuit.gates)
    trace: list[dict] = []
    for _ in range(max_rounds):
        changed = False
        i = 0
        while i < len(gates):
            g = gates[i]
            if is_identity_gate(g, bug):
                trace.append({"rule": "remove", "i": i, "gate": str(g)})
                del gates[i]
                changed = True
                continue
            done = False
            for j in range(i + 1, len(gates)):
                h = gates[j]
                if set(h.qubits) & set(g.qubits):
                    if is_inverse_pair(g, h, bug):
                        trace.append({"rule": "cancel", "i": i, "j": j, "gates": [str(g), str(h)]})
                        del gates[j]
                        del gates[i]
                        done = True
                    else:
                        m = merged(g, h, bug)
                        if m is not None:
                            trace.append({"rule": "merge", "i": i, "j": j, "gates": [str(g), str(h)],
                                          "result": "identity" if m == "identity" else _gate_json(m)})
                            if m == "identity":
                                del gates[j]
                                del gates[i]
                            else:
                                gates[j] = m
                                del gates[i]
                            done = True
                    if done or not commutes(g, h, bug):
                        break
            if done:
                changed = True
                i = max(0, i - 1)
            else:
                i += 1
        if not changed:
            break
    out = Circuit(circuit.num_qubits, gates, f"{circuit.name}_opt", circuit.global_phase, circuit.measured)
    return out, trace


def _gate_json(g: Gate) -> dict:
    return {"name": g.name, "qubits": list(g.qubits),
            "params": [str(p) if getattr(p, "free_symbols", None) else float(p) for p in g.params]}


def _param_eq(a, b) -> bool:
    if isinstance(a, str) or getattr(b, "free_symbols", None):
        return str(a) == str(b)
    return abs(float(a) - float(b)) <= 1e-9


def replay(original: Circuit, trace: list[dict], target: Circuit) -> dict:
    """Independent proof checker for a rewrite trace (uses only the *sound* rule base)."""
    gates = list(original.gates)
    for step_no, st in enumerate(trace):
        rule = st.get("rule")
        try:
            if rule == "remove":
                i = st["i"]
                if not is_identity_gate(gates[i]):
                    return _bad(step_no, st, f"gate {gates[i]} is not an identity")
                del gates[i]
            elif rule in ("cancel", "merge"):
                i, j = st["i"], st["j"]
                if not 0 <= i < j < len(gates):
                    return _bad(step_no, st, "positions out of range")
                g, h = gates[i], gates[j]
                if not _path_clear(gates, i, j):
                    blocker = next(k for k in range(i + 1, j) if not commutes(g, gates[k]))
                    return _bad(step_no, st, f"gate {g} does not provably commute with {gates[blocker]} "
                                             f"at position {blocker}")
                if rule == "cancel":
                    if not is_inverse_pair(g, h):
                        return _bad(step_no, st, f"{g} and {h} are not inverses")
                    del gates[j]
                    del gates[i]
                else:
                    m = merged(g, h)
                    if m is None:
                        return _bad(step_no, st, f"{g} and {h} cannot be merged")
                    claimed = st.get("result")
                    if m == "identity":
                        if claimed != "identity":
                            return _bad(step_no, st, "merge result mismatch")
                        del gates[j]
                        del gates[i]
                    else:
                        if claimed == "identity" or claimed["name"] != m.name or \
                                not all(_param_eq(a, b) for a, b in zip(claimed["params"], m.params)):
                            return _bad(step_no, st, f"merge should give {m}, certificate claims {claimed}")
                        gates[j] = m
                        del gates[i]
            else:
                return _bad(step_no, st, f"unknown rule '{rule}'")
        except (IndexError, KeyError, TypeError) as exc:
            return _bad(step_no, st, f"malformed step: {exc}")
    final = Circuit(original.num_qubits, gates)
    if final.fingerprint() != Circuit(target.num_qubits, list(target.gates)).fingerprint():
        return {"valid": False, "steps_checked": len(trace), "reason": "replayed circuit differs from claimed result"}
    return {"valid": True, "steps_checked": len(trace)}


def _bad(step_no, st, reason):
    return {"valid": False, "failed_step": step_no, "step": st, "reason": reason}


def audit_rules(samples: int = 40, seed: int = 0) -> dict:
    """Check the trusted rule base against dense unitaries on random small instances."""
    import numpy as np

    from .sim import equal_up_to_phase, unitary
    rng = np.random.default_rng(seed)
    names = ["x", "z", "h", "s", "sdg", "t", "tdg", "rz", "rx", "p", "cx", "cz", "ccx", "swap", "sx", "crz"]
    checked = failures = 0
    for _ in range(samples * 10):
        a = _rand_gate(rng, names, 3)
        b = _rand_gate(rng, names, 3)
        if commutes(a, b):
            checked += 1
            ab = Circuit(3, [a, b])
            ba = Circuit(3, [b, a])
            if not equal_up_to_phase(unitary(ab), unitary(ba))[0]:
                failures += 1
        m = merged(a, b)
        if m is not None:
            checked += 1
            ref = unitary(Circuit(3, [a, b]))
            got = np.eye(8) if m == "identity" else unitary(Circuit(3, [m]))
            if not equal_up_to_phase(ref, got)[0]:
                failures += 1
        if is_inverse_pair(a, b):
            checked += 1
            if not equal_up_to_phase(unitary(Circuit(3, [a, b])), np.eye(8))[0]:
                failures += 1
    return {"instances_checked": checked, "failures": failures, "sound": failures == 0}


def _rand_gate(rng, names, n):
    from .circuit import GATE_ARITY
    nm = names[rng.integers(len(names))]
    k, npar = GATE_ARITY[nm]
    qs = tuple(int(x) for x in rng.permutation(n)[:k])
    params = tuple(float(rng.choice([math.pi / 4, -math.pi / 4, math.pi / 2, 0.3, -0.3])) for _ in range(npar))
    return Gate(nm, qs, params)
