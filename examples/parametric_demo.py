"""Symbolic verification of a parameterised rewrite: rz(a) rz(b) == rz(a + b) for ALL a, b."""
import sympy as sp

from qveritas import Circuit, check_equivalence

a, b = sp.symbols("a b", real=True)
lhs = Circuit(2).rz(a, 0).cx(0, 1).rz(b, 0)        # rz commutes through the CNOT control
rhs = Circuit(2).cx(0, 1).rz(a + b, 0)
print(check_equivalence(lhs, rhs).to_dict()["verdict"])   # equivalent (symbolic proof)

wrong = Circuit(2).cx(0, 1).rz(a - b, 0)
r = check_equivalence(lhs, wrong)
print(r.verdict, r.counterexample)                          # not_equivalent + concrete (a, b)
