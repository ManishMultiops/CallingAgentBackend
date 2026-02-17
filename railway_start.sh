#!/bin/bash
set -e

# Railway Backend Start Script
echo "🔧 Starting Backend Service on Railway..."

# Script should be run from CallingBackend directory
# If run from root, cd into CallingBackend
if [ ! -f "manage.py" ]; then
    cd CallingBackend || exit 1
fi

# Run migrations
echo "📦 Running migrations..."
python3 manage.py migrate --noinput

# Collect static files
echo "📁 Collecting static files..."
python3 manage.py collectstatic --noinput

# Start Gunicorn with Uvicorn workers (ASGI)
PORT=${PORT:-8000}
echo "🚀 Starting Uvicorn (via Gunicorn) on port $PORT..."
# Key changes: 
# 1. Use calling_agent.asgi:application (not wsgi)
# 2. Use uvicorn.workers.UvicornWorker class
# 3. Removed --threads (not used with Uvicorn workers)
gunicorn calling_agent.asgi:application \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:$PORT \
  --workers 3 \
  --timeout 120 \
  --keep-alive 20 \
  --access-logfile - \
  --error-logfile -
