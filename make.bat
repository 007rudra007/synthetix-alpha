@echo off
REM Synthetix Alpha — Windows convenience script
REM Usage: make.bat <target> [TICKER=RELIANCE.NS]

SET TARGET=%1
SET TICKER=%2
IF "%TICKER%"=="" SET TICKER=RELIANCE.NS

IF "%TARGET%"=="install" GOTO install
IF "%TARGET%"=="test" GOTO test
IF "%TARGET%"=="lint" GOTO lint
IF "%TARGET%"=="run" GOTO run
IF "%TARGET%"=="dashboard" GOTO dashboard
IF "%TARGET%"=="health" GOTO health
IF "%TARGET%"=="clean" GOTO clean
GOTO help

:install
    echo Installing dependencies...
    pip install -r requirements.txt
    GOTO end

:test
    echo Running tests...
    python -m pytest tests/ -v --tb=short
    GOTO end

:lint
    echo Running linter...
    python -m ruff check .
    GOTO end

:run
    echo Running analysis for %TICKER%...
    SET PYTHONIOENCODING=utf-8
    python run.py %TICKER%
    GOTO end

:dashboard
    echo Starting Streamlit dashboard...
    streamlit run dashboard/app.py
    GOTO end

:health
    echo Running health check...
    python scripts/health_check.py
    GOTO end

:clean
    echo Cleaning cache and logs...
    IF EXIST data\cache rmdir /s /q data\cache
    IF EXIST logs rmdir /s /q logs
    IF EXIST __pycache__ rmdir /s /q __pycache__
    GOTO end

:help
    echo.
    echo Synthetix Alpha — make.bat
    echo Usage: make.bat [target] [TICKER=symbol]
    echo.
    echo Targets:
    echo   install    Install dependencies
    echo   test       Run all tests
    echo   lint       Run ruff linter
    echo   run        Run CLI analysis (default: RELIANCE.NS)
    echo   dashboard  Launch Streamlit dashboard
    echo   health     Run health check
    echo   clean      Remove cache and logs
    echo.

:end
