#!/bin/bash
# Generate a self-signed TLS certificate for local development.
# For production, replace with a real certificate (e.g. Let's Encrypt).

set -e

CERTS_DIR="$(dirname "$0")/certs"
mkdir -p "$CERTS_DIR"

openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
  -keyout "$CERTS_DIR/watchman.key" \
  -out    "$CERTS_DIR/watchman.crt" \
  -subj   "/C=IN/ST=Telangana/L=Hyderabad/O=Watchman/CN=watchman.local"

echo "✅ Self-signed certificate generated:"
echo "   $CERTS_DIR/watchman.crt"
echo "   $CERTS_DIR/watchman.key"
echo ""
echo "Add to /etc/hosts for local access:"
echo "   127.0.0.1  watchman.local"
echo "   127.0.0.1  api.watchman.local"
