# Quick Start Script for Traffic Violation Detection System
# Run this script to launch the Streamlit application

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Traffic Violation Detection System" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if streamlit is installed
Write-Host "Checking dependencies..." -ForegroundColor Yellow
$streamlitInstalled = Get-Command streamlit -ErrorAction SilentlyContinue

if (-not $streamlitInstalled) {
    Write-Host "Streamlit not found. Installing dependencies..." -ForegroundColor Red
    pip install -r requirements_streamlit.txt
}

Write-Host ""
Write-Host "Starting Streamlit application..." -ForegroundColor Green
Write-Host ""
Write-Host "The application will open in your default browser" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
Write-Host ""

# Launch Streamlit
streamlit run streamlit_violation_app.py
