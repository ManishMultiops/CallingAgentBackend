#!/bin/bash
# Thin wrapper to the root-level start_all.sh to avoid duplicate logic
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "🔁 Delegating to root start script at: $PROJECT_ROOT/start_all.sh"
cd "$PROJECT_ROOT" || exit 1
./start_all.sh
