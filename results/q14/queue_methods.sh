#!/bin/bash
cd /c/work/MEMCOLLAPSE
PY=/c/Users/vinh.dq4/AppData/Local/anaconda3/envs/py313/python.exe
mkdir -p results/q14/logs
for d in heron city; do
  bank=data/claims_${d}.json; [ "$d" = heron ] && bank=data/claims_heron.json
  $PY scripts/run_methods.py --model Qwen/Qwen2.5-14B-Instruct --4bit --lean \
    --bank $bank --name $d --strategies rolling-imp ledger-tier \
    --out results/q14 > results/q14/logs/methods_$d.log 2>&1
done
