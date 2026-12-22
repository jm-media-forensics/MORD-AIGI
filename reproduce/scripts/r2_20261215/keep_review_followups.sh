#!/usr/bin/env bash
set -u
role="$1"
if [ "$role" = lab ]; then
    cd /home/ubuntu/reviewcode || exit 1
    PY=/home/ubuntu/anaconda3/envs/npr/bin/python
else
    cd /root/reviewcode || exit 1
    PY=/root/autodl-tmp/order_env/bin/python
fi
exec 8>"/tmp/reviewcode_followups_supervisor_${role}.lock"
flock -n 8 || exit 1
for attempt in $(seq 1 20); do
    echo "$(date -Is) coordinator role=$role attempt=$attempt"
    if "$PY" -u r2_20261215/run_review_followups.py --role "$role"; then exit 0; fi
    echo "$(date -Is) failed; retrying saved steps in 120 seconds"
    sleep 120
done
echo "$(date -Is) stopped after repeated coordinator failures" >&2
exit 1
