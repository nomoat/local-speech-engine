#!/bin/sh
# Create or update one private Cloud Run service: 4 GiB, one client at a time, no instance when idle.
# usage: linux/cloud-run/deploy.sh <project> <region> <service> <Google account>
# The account deploys the service and is the only one that this script lets call it. The script builds the
# committed files. It stops when a service, image repository or service account of that name is not its own.
# ASR_CPU: the number of virtual processors, 2 by default. ASR_MIN=1 keeps one instance running.
#
# The login may be on a machine without this repository. Write the source archive here, unpack it there, and
# give its full path in ASR_SOURCE:  linux/cloud-run/deploy.sh --pack source.tgz
set -eu
pack() {
    git archive --format=tar.gz -o "$1" HEAD manifest.json tools/bootstrap_assets.py tools/bootstrap_assets.sh \
        solution/src linux nonstream/__init__.py nonstream/recognizer.py nonstream/requirements.txt \
        nonstream/resources.py nonstream/serve.py nonstream/weights.py
}
if [ "${1:-}" = --pack ] && [ $# -eq 2 ]; then
    case $2 in /*) file=$2 ;; *) file=$PWD/$2 ;; esac
    cd "$(dirname "$0")/../.." && pack "$file"
    exit
fi
[ $# -eq 4 ] || { sed -n '3,5p' "$0" >&2; exit 2; }
project=$1 region=$2 name=$3 account=$4 mark=local-speech-engine
cd "$(dirname "$0")/../.."
umask 077
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
g() { gcloud "$@" --project "$project" --account "$account" --quiet; }
runner=$name@$project.iam.gserviceaccount.com
cpu=${ASR_CPU:-2}
# From four processors on, two stay free for the streaming text, which runs while the second pass works.
if [ "$cpu" -ge 4 ]; then streaming=2 second=$((cpu - 2)); else streaming=1 second=$cpu; fi
stop() { echo "$1 already exists and is not from this script." >&2; exit 1; }

# Lists show what exists. A failed list stops the script here, so a missing permission never looks like a free name.
services=$(g run services list --region "$region" --format 'value(metadata.name,metadata.labels.app)')
stores=$(g artifacts repositories list --location "$region" --format 'value(name.basename(),labels.app)')
runners=$(g iam service-accounts list --format 'value(email,description)')
# field 1 is the name, field 2 the mark of this script, or nothing
has() { printf '%s\n' "$1" | awk -F '\t' -v n="$2" '$1 == n { found = 1 } END { exit !found }'; }
own() { printf '%s\n' "$1" | awk -F '\t' -v n="$2" -v m="$mark" '$1 == n && $2 == m { found = 1 } END { exit !found }'; }
free() { if has "$1" "$2" && ! own "$1" "$2"; then stop "$2"; fi; }
free "$services" "$name"
free "$stores" "$name"
free "$runners" "$runner"

own "$stores" "$name" || g artifacts repositories create "$name" --location "$region" \
    --repository-format docker --labels "app=$mark" --description "Images of the Cloud Run service $name"
# The service runs as an account without any role.
own "$runners" "$runner" || g iam service-accounts create "$name" --description "$mark" \
    --display-name "Cloud Run service $name, no roles"

if [ -n "${ASR_SOURCE:-}" ]; then cp "$ASR_SOURCE" "$work/source.tgz"; else pack "$work/source.tgz"; fi
commit=$(gunzip -c "$work/source.tgz" | git get-tar-commit-id) # git archive writes it in the header.
image=$region-docker.pkg.dev/$project/$name/server
tag=$image:$(printf %.12s "$commit")
upload=gs://${project}_cloudbuild/$name # Only this script uses this folder.
g builds submit "$work/source.tgz" --config linux/cloud-run/cloudbuild.yaml --substitutions "_IMAGE=$tag" \
    --gcs-source-staging-dir "$upload"
g storage rm "$upload/**"
digest=$(g artifacts docker images describe "$tag" --format 'value(image_summary.digest)')

cat > "$work/service.yaml" <<Y
apiVersion: serving.knative.dev/v1
kind: Service
metadata:
  name: $name
  labels: {app: $mark, cloud.googleapis.com/location: $region}
  annotations:
    run.googleapis.com/ingress: all
    run.googleapis.com/invoker-iam-disabled: 'false'
    run.googleapis.com/minScale: '${ASR_MIN:-0}'
    run.googleapis.com/maxScale: '1'
spec:
  template:
    metadata:
      labels: {app: $mark}
      annotations:
        autoscaling.knative.dev/minScale: '0'
        autoscaling.knative.dev/maxScale: '1'
        run.googleapis.com/cpu-throttling: 'true'
        run.googleapis.com/startup-cpu-boost: 'false'
        run.googleapis.com/execution-environment: gen2
    spec:
      containerConcurrency: 1
      timeoutSeconds: 3600
      serviceAccountName: $runner
      containers:
        - image: $image@$digest
          ports: [{name: http1, containerPort: 8080}]
          resources: {limits: {cpu: '$cpu', memory: 4Gi}}
          env: [{name: ASR_THREADS, value: '$streaming'}, {name: NS_THREADS, value: '$second'}]
          startupProbe:
            httpGet: {path: /ready, port: 8080}
            periodSeconds: 5
            timeoutSeconds: 3
            failureThreshold: 48
Y
g run services replace "$work/service.yaml" --region "$region"
g run services add-iam-policy-binding "$name" --region "$region" --member "user:$account" --role roles/run.invoker \
    > /dev/null
url=$(g run services describe "$name" --region "$region" --format 'value(status.url)')
printf '{"url": "%s", "account": "%s", "project": "%s", "region": "%s", "service": "%s"}\n' \
    "$url" "$account" "$project" "$region" "$name" > linux/cloud-run/service.json
echo "Deployed $image@$digest"
