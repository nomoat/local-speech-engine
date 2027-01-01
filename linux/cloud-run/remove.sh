#!/bin/sh
# Delete what deploy.sh created: the service, its images and its service account. Reads linux/cloud-run/service.json.
set -eu
cd "$(dirname "$0")"
field() { python3 -c 'import json, sys; print(json.load(open("service.json"))[sys.argv[1]])' "$1"; }
project=$(field project) region=$(field region) name=$(field service) account=$(field account)
g() { gcloud "$@" --project "$project" --account "$account" --quiet; }
g run services delete "$name" --region "$region"
g artifacts repositories delete "$name" --location "$region"
g iam service-accounts delete "$name@$project.iam.gserviceaccount.com"
rm service.json
