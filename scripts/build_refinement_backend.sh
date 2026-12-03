#!/usr/bin/env bash
# Isolated build; never installs packages globally. Source checkout hashes and
# exact source scope are included in the build receipt. Also usable on ICE in a
# job-owned temporary directory by supplying the first positional argument.
set -euo pipefail
dml_root="$(cd "$(dirname "$0")/.." && pwd)"
dependency_root="${1:-$dml_root/runs/policy-refinement-2026-12-01-engineering/dependencies}"
parallel_jobs="${DML_REFINEMENT_BUILD_JOBS:-4}"
mkdir -p "$dependency_root"
dependency_root="$(cd "$dependency_root" && pwd)"
gtsam_revision=43ed4c07232375d5ac8ac9399e7f0f6cc09df453
gtdynamics_revision=6e8347469d7619c963e9c6adfa597bd3c29f2482
for project in gtsam GTDynamics; do
  if [[ ! -d "$dependency_root/$project" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --filter=blob:none --no-checkout \
      "https://github.com/borglab/$project.git" "$dependency_root/$project"
    if [[ "$project" == GTDynamics ]]; then
      git -C "$dependency_root/$project" sparse-checkout set gtdynamics cmake
    fi
    revision="$gtsam_revision"
    [[ "$project" != GTDynamics ]] || revision="$gtdynamics_revision"
    git -C "$dependency_root/$project" fetch --depth 1 origin "$revision"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$dependency_root/$project" checkout "$revision"
  fi
done
[[ "$(git -C "$dependency_root/gtsam" rev-parse HEAD)" == "$gtsam_revision" ]]
[[ "$(git -C "$dependency_root/GTDynamics" rev-parse HEAD)" == "$gtdynamics_revision" ]]
git -C "$dependency_root/gtsam" diff --exit-code HEAD --quiet
git -C "$dependency_root/GTDynamics" diff --exit-code HEAD --quiet
cmake -S "$dependency_root/gtsam" -B "$dependency_root/gtsam-build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$dependency_root/install" \
  -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
  -DGTSAM_BUILD_UNSTABLE=OFF -DGTSAM_BUILD_PYTHON=OFF \
  -DGTSAM_WITH_TBB=OFF -DGTSAM_USE_SYSTEM_EIGEN=OFF \
  -DGTSAM_ENABLE_BOOST_SERIALIZATION=OFF -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF \
  > "$dependency_root/gtsam-configure.log" 2>&1
cmake --build "$dependency_root/gtsam-build" --target install -j "$parallel_jobs" \
  > "$dependency_root/gtsam-build.log" 2>&1
cmake -S "$dml_root/cpp/gtdynamics_refinement" -B "$dependency_root/backend-build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$dependency_root/install" \
  -DCMAKE_INSTALL_PREFIX="$dependency_root/install" \
  -DGTDYNAMICS_SOURCE="$dependency_root/GTDynamics" \
  > "$dependency_root/backend-configure.log" 2>&1
cmake --build "$dependency_root/backend-build" --target install -j "$parallel_jobs" \
  > "$dependency_root/backend-build.log" 2>&1
python3 - "$dependency_root" "$dml_root" <<'PY'
from pathlib import Path
import datetime, hashlib, json, platform, subprocess, sys
deps, root = map(Path, sys.argv[1:])
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
upstream = ["universal_robot/Joint.cpp", "universal_robot/Joint.h",
            "universal_robot/Link.h", "universal_robot/RevoluteJoint.h",
            "utils/DynamicsSymbol.cpp", "utils/values.cpp", "utils/utils.cpp",
            "factors/JointLimitFactorVector.h", "gpmp2/JointLimitCost.h"]
receipt = {
 "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
 "platform": platform.platform(),
 "gtdynamics_revision": subprocess.check_output(["git", "-C", str(deps/"GTDynamics"), "rev-parse", "HEAD"], text=True).strip(),
 "gtsam_revision": subprocess.check_output(["git", "-C", str(deps/"gtsam"), "rev-parse", "HEAD"], text=True).strip(),
 "upstream_sources_sha256": {p: sha(deps/"GTDynamics/gtdynamics"/p) for p in upstream},
 "project_sources_sha256": {str(p.relative_to(root)):sha(p) for p in [*list((root/"cpp/gtdynamics_refinement").glob("*")), root/"scripts/gtdynamics_refinement_backend.py", root/"scripts/check_gtdynamics_refinement.py", root/"scripts/build_refinement_backend.sh"] if p.is_file()},
 "binary_sha256": sha(deps/"install/bin/gtdynamics_refinement"),
 "scope": "Unmodified GTDynamics kinematic joint implementation and joint-limit factors; custom GTSAM tracking/smoothing objective. Parser, dynamics and collision modules not built.",
}
(deps/"build_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
PY
