#!/usr/bin/env bash
# Table 3 on one idle AMD Milan (EPYC 7B13) VM, one run at a time: GBT (exact
# scan), our SMO and LIBSVM, each with bounds recomputed from its solution.
#
#   PROJECT=<your-gcp-project> bash src/gcp_table3_onevm.sh
# Optional: ZONE (us-central1-a), VM (tmlr-table3), WAIT_FOR (a VM to wait
# for first, default tmlr-table1), KEEP=1 to keep the VM. HEAD is what runs.
# If the CPU quota is full, creation is retried every 2 min for up to 12 h.
# Results land in results/gcp_table3_dec2026/. The VM is deleted after the
# copy; as a backstop Google deletes it after 8 h. About 1 h, around $1.
set -euo pipefail
: "${PROJECT:?set PROJECT to your GCP project id}"
ZONE="${ZONE:-us-central1-a}"; VM="${VM:-tmlr-table3}"
WAIT_FOR="${WAIT_FOR-tmlr-table1}"
R=results/gcp_table3_dec2026
G="gcloud --project $PROJECT --quiet"

if [ -n "$($G compute instances list --filter="name=$VM" --format='value(name)')" ]; then
  echo "VM $VM already exists; not touching it"; exit 1
fi
created=0
for i in $(seq 1 360); do
  if ! names="$($G compute instances list --filter="name=$WAIT_FOR" --format='value(name)')"; then
    echo "$(date) could not list VMs, retrying"; sleep 120; continue
  fi
  if [ -n "$WAIT_FOR" ] && [ -n "$names" ]; then
    echo "$(date) waiting for $WAIT_FOR"; sleep 120; continue
  fi
  if err="$($G compute instances create "$VM" --zone "$ZONE" \
      --machine-type n2d-highmem-8 --min-cpu-platform "AMD Milan" \
      --image-family ubuntu-2404-lts-amd64 --image-project ubuntu-os-cloud \
      --boot-disk-size 50GB --max-run-duration 8h \
      --instance-termination-action DELETE 2>&1)"; then created=1; break; fi
  echo "$(date) $err"
  # only capacity problems are worth waiting for
  grep -qiE 'quota|exhausted|capacity|unavailable|enough resources' <<<"$err" || exit 1
  sleep 120
done
[ "$created" = 1 ] || { echo "gave up waiting for CPUs"; exit 1; }

ssh_vm() { $G compute ssh "$VM" --zone "$ZONE" --command "$1"; }
for i in $(seq 1 20); do ssh_vm true && break; sleep 10; done
SRC_TGZ="$(mktemp -d)/tas.tgz"
git archive --format=tar.gz --prefix=tas/ -o "$SRC_TGZ" HEAD -- . ':!results' ':!data'
$G compute scp --zone "$ZONE" "$SRC_TGZ" "$VM:tas.tgz"
ssh_vm "set -e; sudo apt-get update -qq; sudo apt-get install -y -qq python3-venv git tmux curl bzip2;
  tar xzf tas.tgz; cd tas; python3 -m venv .venv; .venv/bin/pip -q install -r requirements.txt;
  ./scripts/fetch_datasets.sh data"
ssh_vm "cd tas && mkdir -p $R && tmux new -d -s rerun 'source .venv/bin/activate;
  { lscpu; free -g; pip freeze; } > $R/machine.txt 2>&1;
  python -u src/table3_lib.py --data-dir data --seeds 5 --out $R/table3.json > $R/table3.log 2>&1;
  echo \$? > $R/DONE'"
echo "$(date) running on $VM"
until ssh_vm "test -f tas/$R/DONE" 2>/dev/null; do sleep 180; done
mkdir -p "$R"
$G compute scp --recurse --zone "$ZONE" "$VM:tas/$R/*" "$R/"
test -s "$R/table3.json"
[ "${KEEP:-0}" = 1 ] || $G compute instances delete "$VM" --zone "$ZONE"
echo "$(date) Done: $R/ (exit code $(cat "$R/DONE"))"
