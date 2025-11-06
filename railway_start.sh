#!/bin/bash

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

# Start Gunicorn
PORT=${PORT:-8000}
echo "🚀 Starting Gunicorn on port $PORT..."
gunicorn calling_agent.wsgi:application --bind 0.0.0.0:$PORT --workers 2 --timeout 120 --access-logfile - --error-logfile -
