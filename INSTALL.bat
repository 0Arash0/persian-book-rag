@echo off
cd /d "%~dp0"
echo ============================================================
echo   Book RAG System - Installing dependencies
echo ============================================================
echo.

python --version
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.11 first.
    pause
    exit /b 1
)

echo Installing required packages (this may take a few minutes)...
python -m pip install --upgrade pip
python -m pip install requests beautifulsoup4 lxml --only-binary :all:
python -m pip install "torch==2.1.2" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "transformers==4.36.2"
python -m pip install "sentence-transformers==2.3.1"
python -m pip install numpy pandas streamlit tqdm --only-binary :all:
python -m pip install flask flask-cors --only-binary :all:

echo.
echo ============================================================
echo  Done! Next steps:
echo  1) python crawler.py     (collect book data)
echo  2) python indexer.py     (build vector database)
echo  3) RUN_ALL.bat            (launch the app)
echo ============================================================
pause
