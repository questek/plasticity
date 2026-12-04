#!/bin/bash
# Build the solver and the reference external constitutive model, then run one deck on the
# built-in model and one through the plug-in interface. Runs inside the deal.II container
# (.github/workflows/ci.yml); from the repository root.
set -euo pipefail

cmake . && make -j "$(nproc)"
(cd applications/crystalPlasticity && cmake . && make release)
(cd applications/externalConstitutiveModels/elastic && cmake . && make)

run_deck() {
  (cd "applications/crystalPlasticity/$1" && rm -rf results && mpirun -np 2 ../../main prm.prm)
}

# Built-in model: von Mises stress within the tolerance upstream's compile tests use (1e-2).
run_deck fcc/simpleTension
python3 - <<'EOF'
import sys
import numpy as np

ref = np.loadtxt("tests/compile_tests/fcc/simpleTension/correct_stressstrain.txt", skiprows=1)
new = np.loadtxt("applications/crystalPlasticity/fcc/simpleTension/results/stressstrain.txt", skiprows=1)
if len(new) < len(ref):
    sys.exit(f"simpleTension stopped after {len(new)} of {len(ref)} increments")


def von_mises(s):
    d = s[:, 0:3] - np.roll(s[:, 0:3], -1, axis=1)
    return np.sqrt(0.5 * (d**2).sum(axis=1) + 3 * (s[:, 3:6] ** 2).sum(axis=1))


ref_vm, new_vm = von_mises(ref[:, 6:12]), von_mises(new[: len(ref), 6:12])
loaded = ref_vm > 1e-6 * ref_vm.max()
worst = np.max(np.abs(new_vm[loaded] - ref_vm[loaded]) / ref_vm[loaded])
print(f"simpleTension: worst relative von Mises stress difference {worst:.2e}")
if not worst <= 1e-2:
    sys.exit("simpleTension stress differs from upstream's reference by more than 1e-2")
EOF

# Plug-in interface: the reference model loads, passes the version check and completes. A load
# failure, a version mismatch or a model failure exits nonzero; stress values are not checked here.
run_deck fcc/simpleTension_ExternalElastic
