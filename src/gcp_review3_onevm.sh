#!/usr/bin/env bash
# Runs for the third paperreview.ai review (Dec 2026), on idle AMD Milan
# (EPYC 7B13) VMs of the same configuration as Tables 1-3, one run at a time
# per VM.  PART selects the work:
#   PART=A  timing runs: progress at certified gaps 1e-2/1e-3/1e-4 (MDM, GBT
#           k=16, BPCG, lazified BPCG; the Enhanced Triangle Algorithm with a
#           300 s cap), k sweep, column-cache budgets, training-set sizes
#   PART=B  exact-scan block diagnostics (guard rejections, capped leading
#           pairs, forced drops, realised gain ratios, k = 1..32) and the
#           controlled screening comparison (radius x frequency, same solver)
#
# Run from your own machine, with gcloud signed in:
#   PROJECT=<your-gcp-project> PART=A bash src/gcp_review3_onevm.sh
# Optional: ZONE (default us-central1-a), VM (default tmlr-review3-<part>),
#           KEEP=1 to keep the VM. Run from the repository root; HEAD is what runs.
# Results land in ./results/gcp_review3_dec2026/ on your machine; the VM is
# deleted at the end unless KEEP=1.  Expected: A about 4 h, B about 3 h
# (n2d-highmem-8, about $0.6 per hour each).
set -euo pipefail
: "${PROJECT:?set PROJECT to your GCP project id}"
: "${PART:?set PART to A or B}"
ZONE="${ZONE:-us-central1-a}"; VM="${VM:-tmlr-review3-$(echo "$PART" | tr AB ab)}"
G="gcloud --project $PROJECT"
R=results/gcp_review3_dec2026

$G compute instances create "$VM" --zone "$ZONE" \
  --machine-type n2d-highmem-8 --min-cpu-platform "AMD Milan" \
  --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
  --boot-disk-size 50GB

ssh_vm() { $G compute ssh "$VM" --zone "$ZONE" --command "$1"; }
for i in $(seq 1 20); do ssh_vm true && break; sleep 10; done

SRC_TGZ="$(mktemp -d)/tas.tgz"
git archive --format=tar.gz --prefix=tas/ -o "$SRC_TGZ" HEAD -- . ':!results' ':!data'
$G compute scp --zone "$ZONE" "$SRC_TGZ" "$VM:tas.tgz"
ssh_vm "set -e; sudo apt-get update -qq; sudo apt-get install -y -qq python3-venv git tmux curl bzip2;
  tar xzf tas.tgz;
  cd tas; python3 -m venv .venv; .venv/bin/pip -q install -r requirements.txt;
  ./scripts/fetch_datasets.sh data"

# The job runs from a script file on the VM (no nested shell quoting).
JOB_SH="$(mktemp -d)/job.sh"
{
  echo 'set -u; source .venv/bin/activate; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1'
  echo "R=$R; PART=$PART"
  cat <<'COMMON'
mkdir -p $R
{ lscpu; free -g; python -c "import numpy,scipy,sklearn;print(numpy.__version__,scipy.__version__,sklearn.__version__)"; } > $R/machine_$PART.txt 2>&1
KC="ijcnn1-kl2 w8a-kl2 a9a-kl2 covtype-kl2"
SP="python -u src/step_profile.py --data-dir data --seeds 3"
COMMON
  if [ "$PART" = A ]; then cat <<'PARTA'
$SP --solvers mdm-exact block16-exact bpcg lbpcg --tag tol --opts '{"eps":1e-4,"cap":600,"marks":[1e-2,1e-3,1e-4]}' --out $R/A_tol.json > $R/A_tol.log 2>&1
$SP --solvers eta --tag tol --opts '{"eps":1e-4,"cap":300,"marks":[1e-2,1e-3,1e-4]}' --out $R/A_tol.json >> $R/A_tol.log 2>&1
$SP --solvers guarded1-exact block2-exact block4-exact block8-exact block16-exact block32-exact --tag ksweep --out $R/A_ksweep.json > $R/A_ksweep.log 2>&1
for B in 1000 4000; do
  $SP --cells $KC --solvers mdm-exact block16-exact --tag cache$B --opts "{\"cache_max\":$B,\"cap\":300,\"marks\":[1e-2,1e-3]}" --out $R/A_cache.json >> $R/A_cache.log 2>&1
done
for N in 2500 5000 20000; do
  $SP --cells $KC --solvers mdm-exact block16-exact --tag n$N --opts "{\"n_sub\":$N,\"marks\":[1e-2,1e-3]}" --out $R/A_size.json >> $R/A_size.log 2>&1
done
PARTA
  else cat <<'PARTB'
python -u src/block_diagnostics.py --data-dir data --exact --cells gisette-l2 $KC --ks 1 2 4 8 16 32 --seeds 3 --out $R/B_diag_exact.json > $R/B_diag_exact.log 2>&1
python -u src/screening_real.py --data-dir data --seeds 2 --epss 1e-3 1e-5 --radii ball legacy --everys 10 100 --out $R/B_screen_real.json > $R/B_screen_real.log 2>&1
python -u src/screening_synth.py --radii ball legacy --everys 10 100 --out $R/B_screen_synth.json > $R/B_screen_synth.log 2>&1
PARTB
  fi
  echo 'touch $R/DONE_$PART'
} > "$JOB_SH"
$G compute scp --zone "$ZONE" "$JOB_SH" "$VM:tas/job.sh"
ssh_vm "cd tas && tmux new -d -s rerun 'bash job.sh > job.log 2>&1'"

echo "Running PART=$PART on $VM. Waiting for it to finish (checks every 5 min)..."
until ssh_vm "test -f tas/$R/DONE_$PART" 2>/dev/null; do sleep 300; done
mkdir -p $R
$G compute scp --recurse --zone "$ZONE" "$VM:tas/$R/*" $R/
[ "${KEEP:-0}" = 1 ] || $G compute instances delete "$VM" --zone "$ZONE" --quiet
echo "Done: $R/"
