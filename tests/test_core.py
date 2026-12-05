import math

import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qveritas.circuit import GATE_ARITY, Circuit, Gate, gate_matrix, to_controlled_ops
from qveritas.dd import DDPackage, dd_equivalence
from qveritas.exact import DOmega, exact_statevector, exact_unitary_equivalence
from qveritas.qasm import dumps, loads, to_qiskit
from qveritas.sim import equal_up_to_phase, probabilities, statevector, unitary


@pytest.mark.parametrize("name", sorted(GATE_ARITY))
def test_gate_matrices_match_qiskit_and_dd_decomposition(name):
    rng = np.random.default_rng(hash(name) % 2**32)
    nq, npar = GATE_ARITY[name]
    k = nq if nq > 0 else 4
    c = Circuit(4)
    c.add(name, *rng.permutation(4)[:k], params=rng.uniform(-3, 3, npar))
    u = unitary(c)
    assert equal_up_to_phase(u, Operator(to_qiskit(c)).data)[0]
    pkg = DDPackage(4)
    e = pkg.identity()
    for o in to_controlled_ops(c):
        e = pkg.mul(pkg.gate(o.matrix, o.target, o.controls), e)
    assert equal_up_to_phase(pkg.to_matrix(e), u)[0]


def test_little_endian_convention():
    c = Circuit(3).x(0)
    assert np.argmax(np.abs(statevector(c))) == 1
    assert np.allclose(probabilities(statevector(c), [0]), [0, 1])


def test_domega_ring():
    w = DOmega.omega(1)
    assert (w * w * w * w) == DOmega((-1, 0, 0, 0))
    s = DOmega.inv_sqrt2()
    assert (s * s) == DOmega((1, 0, 0, 0), 1)
    assert abs((s + s).to_complex() - math.sqrt(2)) < 1e-12
    assert w.conj() * w == DOmega((1, 0, 0, 0))


def test_exact_statevector_bell():
    v = exact_statevector(Circuit(2).h(0).cx(0, 1))
    assert v[1].is_zero() and v[2].is_zero() and v[0] == v[3] == DOmega.inv_sqrt2()


def test_exact_and_dd_equivalence():
    c1 = Circuit(3).h(0).cx(0, 1).t(1).cx(1, 2).s(2).h(2).ccx(0, 1, 2)
    c2 = c1.copy()
    c2.gates[2:2] = [Gate("h", (1,)), Gate("h", (1,))]
    c3 = c1.copy()
    c3.gates[2] = Gate("tdg", (1,))
    assert exact_unitary_equivalence(c1, c2)["equivalent"]
    assert not exact_unitary_equivalence(c1, c3)["equivalent"]
    assert dd_equivalence(c1, c2)["equivalent"]
    assert not dd_equivalence(c1, c3)["equivalent"]


def test_global_phase_is_ignored_relative_phase_is_not():
    a = Circuit(1).rz(0.7, 0)
    b = Circuit(1).p(0.7, 0)
    assert dd_equivalence(a, b)["equivalent"]
    c = Circuit(2).cp(0.7, 0, 1)
    d = Circuit(2).crz(0.7, 0, 1)
    assert not dd_equivalence(c, d)["equivalent"]


def test_dd_scales_to_wide_structured_circuits():
    n = 48
    a = Circuit(n).h(0)
    for i in range(n - 1):
        a.cx(i, i + 1).t(i + 1)
    b = a.copy()
    b.gates[3:3] = [Gate("cx", (5, 6)), Gate("cx", (5, 6))]
    assert dd_equivalence(a, b)["equivalent"]


def test_qasm_roundtrip():
    c = Circuit(3).h(0).cx(0, 1).rz(0.25, 2).ccx(0, 1, 2).t(1).swap(0, 2).cp(math.pi / 8, 1, 2)
    c2 = loads(dumps(c))
    assert equal_up_to_phase(unitary(c), unitary(c2))[0]


def test_qasm3_import():
    src = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];'
    c = loads(src)
    assert c.num_qubits == 2 and c.gate_counts() == {"cx": 1, "h": 1}


@pytest.mark.parametrize("seed", range(40))
def test_property_dd_agrees_with_dense(seed):
    """Property-based: DD verdict == dense-unitary ground truth on random circuits and mutants."""
    from qveritas.dataset import ROT_GATES, mutate, random_circuit
    rng = np.random.default_rng(seed)
    a = random_circuit(int(rng.integers(2, 5)), int(rng.integers(3, 20)), rng, ROT_GATES)
    b = mutate(a, ["delete_gate", "swap_adjacent", "perturb_angle"][seed % 3], rng) or a
    truth = equal_up_to_phase(unitary(a), unitary(b))[0]
    assert dd_equivalence(a, b)["equivalent"] == truth
