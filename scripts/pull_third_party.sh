#!/usr/bin/env bash
# Fetch the open-source reference repositories used for design (not vendored; licences: Apache-2.0, MIT).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
[ -d third_party/auto-ontology ] || git clone https://github.com/NVIDIA/auto-ontology.git third_party/auto-ontology
[ -d third_party/MeMo ] || git clone https://github.com/arunv3rma/MeMo.git third_party/MeMo
git -C third_party/auto-ontology checkout -q 875245c   # NVIDIA Auto Ontology (Apache-2.0), reviewed 1 Dec 2026
git -C third_party/MeMo checkout -q a679d32            # MeMo: Memory as a Model (MIT), reviewed 1 Dec 2026
echo "third_party/ ready"
