#!/bin/bash
# Resume-safe training with automatic retry (finished runs are skipped on every restart).
for i in 1 2 3 4 5 6 7 8 9 10; do
  python src/03_train_eval.py && break
  echo "=== crashed, retry $i in 60 s"; sleep 60
done
