#!/bin/bash

# Local Backend Start Script
# This is for LOCAL DEVELOPMENT ONLY

echo "🔧 Starting Backend Service (LOCAL DEVELOPMENT)..."
echo "📍 Using SQLite database and Django dev server"
echo ""

# Activate virtual environment if exists
if [ -d "venv" ]; then
    source venv/bin/activate
fi

# Run migrations
echo "📦 Running migrations..."
python3 manage.py migrate

# Start Django development server
echo "🚀 Starting Django development server on port 8080..."
python3 manage.py runserver 8080





