P=${PYTHON:-python3}
for s in 1 2 3 4; do
  echo "ablation$s start $(date)"
  $P ablation.py $s > ablation_seed$s.log 2>&1 || { echo "ablation$s FAILED $(date) - CHAIN STOPPED"; exit 1; }
  echo "ablation$s DONE $(date)"
done
echo "CHAIN ALL DONE $(date)"
