#!/bin/bash
# fetch PPR10K; Hugging Face is blocked on some networks, so keep retrying for up to a day
cd "$(dirname "$0")/.."
export SSL_CERT_FILE=/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem
for i in $(seq 1 288); do .venv/bin/python -I scripts/ppr10k_fetch.py data/ppr10k && break; sleep 300; done
