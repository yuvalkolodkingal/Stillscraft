#!/bin/bash
cd "$(dirname "$0")/../data/ava"
for s in fast balanced best; do "${STILLSCRAFT:-stillscraft}" --embed list.txt "fp-$s.jsonl" --size $s; done
