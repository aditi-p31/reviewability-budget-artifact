#!/usr/bin/env bash
set -euo pipefail

revision="4c65121fd48b495017d725014fe0e4cdb4b599e5"
destination="${1:-data/raw}"
base_url="https://huggingface.co/datasets/hao-li/AIDev/resolve/${revision}"

files=(
  pull_request.parquet
  repository.parquet
  pr_comments.parquet
  pr_reviews.parquet
  pr_review_comments_v2.parquet
  pr_commits.parquet
  pr_commit_details.parquet
  pr_timeline.parquet
  pr_task_type.parquet
)

mkdir -p "${destination}"
for filename in "${files[@]}"; do
  target="${destination}/${filename}"
  partial="${target}.part"
  if [[ -s "${target}" ]]; then
    echo "present ${filename}"
    continue
  fi
  echo "downloading ${filename}"
  curl --location --fail --show-error --continue-at - --output "${partial}" "${base_url}/${filename}"
  mv "${partial}" "${target}"
done

shasum -a 256 "${destination}"/*.parquet

