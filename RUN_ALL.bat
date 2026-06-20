@echo off
cd /d "%~dp0"
echo ============================================================
echo   Starting Book RAG System (Streamlit + Flask API)
echo ============================================================
echo.

if not exist "faiss_index\embeddings.npy" (
    echo ERROR: Database not built yet.
    echo Please run: python crawler.py
    echo Then run:   python indexer.py
    pause
    exit /b 1
)

echo Starting Flask API in a new window (port 5000)...
start "Book RAG - Flask API" cmd /k "cd /d "%~dp0" && python api.py"

echo Waiting for Flask to initialize...
timeout /t 5 /nobreak > nul

echo Starting Streamlit UI in a new window (port 8501)...
REM --server.headless true  ->  Streamlit will NOT auto-open a browser tab itself
start "Book RAG - Streamlit UI" cmd /k "cd /d "%~dp0" && python -m streamlit run app.py --server.headless true"

echo Waiting for servers to come online...
timeout /t 7 /nobreak > nul

echo Opening browser tabs (one each)...
start http://localhost:5000
start http://localhost:8501

echo.
echo ============================================================
echo   Both servers are running in separate windows.
echo   Flask API:     http://localhost:5000
echo   Streamlit UI:  http://localhost:8501
echo   Close those windows to stop the servers.
echo ============================================================
pause
