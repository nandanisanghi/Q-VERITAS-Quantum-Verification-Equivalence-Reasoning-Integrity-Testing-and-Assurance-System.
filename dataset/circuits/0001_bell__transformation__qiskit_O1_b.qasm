OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
rz(1/2*pi) q[0];
sx q[0];
rz(1/2*pi) q[0];
cx q[0],q[1];
