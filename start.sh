#!/bin/bash

echo "🚀 Traffic Violation Detection System - Quick Start"
echo "=================================================="
echo ""

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    python -m venv .venv
fi

echo "🔌 Activating virtual environment..."
source .venv/bin/activate

echo "📥 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "✅ Setup complete!"
echo ""
echo "🎯 Starting Streamlit app..."
echo "   Access at: http://localhost:8501"
echo ""

streamlit run streamlit_violation_app.py
