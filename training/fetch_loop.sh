#!/bin/bash
# keep fetching the FiveK RAW sample until all are there (each pass skips what is already done)
cd "$(dirname "$0")/../data/fivek"
for pass in $(seq 1 40); do
  ../../.venv/bin/python -I ../../scripts/fivek_fetch.py dngs . 3000 16
done
