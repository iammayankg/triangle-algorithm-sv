#!/usr/bin/env bash
# Follow-up runs for the rev8 review (Dec 2026), on one idle AMD Milan
# (EPYC 7B13) VM, one run at a time:
#  1. Tables 1 and 2 with 10 seeds: exact-scan MDM, guarded k=1, block k=16,
#     side-support BPCG, and the prioritised guarded k=1 and block k=16;
#  2. gisette screening (src/screening_real.py) with the radius of the paper;
#  3. synthetic two-cloud screening (src/screening_synth.py), same radius.
#
# Run from your own machine, with gcloud signed in:
#   PROJECT=<your-gcp-project> bash src/gcp_table1_onevm.sh
# Optional: ZONE (default us-central1-a), VM (default tmlr-followup),
#           KEEP=1 to keep the VM. Run from the repository root; HEAD is what runs.
# Results land in ./results/gcp_followup_dec2026/ on your machine; the VM is deleted
# at the end unless KEEP=1. Expected run time about 2-3 h (about $1-2 on n2d-highmem-8).
set -euo pipefail
: "${PROJECT:?set PROJECT to your GCP project id}"
ZONE="${ZONE:-us-central1-a}"; VM="${VM:-tmlr-followup}"
G="gcloud --project $PROJECT"

$G compute instances create "$VM" --zone "$ZONE" \
  --machine-type n2d-highmem-8 --min-cpu-platform "AMD Milan" \
  --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
  --boot-disk-size 50GB

ssh_vm() { $G compute ssh "$VM" --zone "$ZONE" --command "$1"; }
for i in $(seq 1 20); do ssh_vm true && break; sleep 10; done

# The repo is private, so send the committed code (HEAD, without data/ and
# results/) from the local checkout instead of cloning on the VM.
SRC_TGZ="$(mktemp -d)/tas.tgz"
git archive --format=tar.gz --prefix=tas/ -o "$SRC_TGZ" HEAD -- . ':!results' ':!data'
$G compute scp --zone "$ZONE" "$SRC_TGZ" "$VM:tas.tgz"
ssh_vm "set -e; sudo apt-get update -qq; sudo apt-get install -y -qq python3-venv git tmux curl bzip2;
  tar xzf tas.tgz;
  cd tas; python3 -m venv .venv; .venv/bin/pip -q install -r requirements.txt;
  ./scripts/fetch_datasets.sh data"

ssh_vm "cd tas && tmux new -d -s rerun 'source .venv/bin/activate; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1;
  mkdir -p results/gcp_followup_dec2026; R=results/gcp_followup_dec2026;
  { lscpu; free -g; python -c \"import numpy,scipy,sklearn;print(numpy.__version__,scipy.__version__,sklearn.__version__)\"; } > \$R/machine.txt 2>&1;
  python -u src/step_profile.py --data-dir data --seeds 10 --solvers mdm-exact guarded1-exact block16-exact bpcg-side guarded1 block16 --out \$R/tables12.json > \$R/tables12.log 2>&1;
  python -u src/screening_real.py --data-dir data --seeds 3 --radius ball --out \$R/screening_real_ball.json > \$R/screening_real_ball.log 2>&1;
  python -u src/screening_synth.py --radius ball --out \$R/screening_synth_ball.json > \$R/screening_synth_ball.log 2>&1;
  touch \$R/DONE'"

echo "Running on $VM. Waiting for it to finish (checks every 5 min)..."
until ssh_vm "test -f tas/results/gcp_followup_dec2026/DONE" 2>/dev/null; do sleep 300; done
mkdir -p results/gcp_followup_dec2026
$G compute scp --recurse --zone "$ZONE" "$VM:tas/results/gcp_followup_dec2026/*" results/gcp_followup_dec2026/
[ "${KEEP:-0}" = 1 ] || $G compute instances delete "$VM" --zone "$ZONE" --quiet
echo "Done: results/gcp_followup_dec2026/"
