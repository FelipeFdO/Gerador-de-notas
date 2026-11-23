@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal EnableDelayedExpansion

set "PYTHON_EXE=python"

REM Testa se o python real esta funcionando (o atalho da Microsoft Store falha com -c)
python -c "import sys" >nul 2>&1
if not errorlevel 1 goto :check_deps

REM Procura instalacao padrao do Python 3.12 caso nao esteja no PATH desta janela
if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    set "PYTHON_EXE=%LocalAppData%\Programs\Python\Python312\python.exe"
    goto :check_deps
)

echo Python nao encontrado. Instalando Python 3.12 automaticamente...
echo (Pode aparecer uma janela de permissao ou progresso; aguarde concluir.)
echo.

where winget >nul 2>&1
if not errorlevel 1 (
    winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
)

if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    set "PYTHON_EXE=%LocalAppData%\Programs\Python\Python312\python.exe"
    goto :check_deps
)

echo Baixando instalador oficial do Python 3.12...
powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile '%TEMP%\python_installer.exe'"
if exist "%TEMP%\python_installer.exe" (
    "%TEMP%\python_installer.exe" /passive PrependPath=1 Include_test=0
    del "%TEMP%\python_installer.exe" >nul 2>&1
)

if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    set "PYTHON_EXE=%LocalAppData%\Programs\Python\Python312\python.exe"
    goto :check_deps
)

echo.
echo [ERRO] Nao foi possivel instalar o Python automaticamente.
echo Baixe em: https://www.python.org/downloads/ (marque "Add python.exe to PATH").
pause
exit /b 1

:check_deps
echo Verificando dependencias (opencv-python, mediapipe, numpy)...
"%PYTHON_EXE%" -c "import cv2, mediapipe, numpy" >nul 2>&1
if errorlevel 1 (
    echo Instalando bibliotecas necessarias...
    "%PYTHON_EXE%" -m pip install --upgrade pip
    "%PYTHON_EXE%" -m pip install opencv-python mediapipe numpy
)

echo.
echo Iniciando o Coletor de Gestos...
"%PYTHON_EXE%" coletar_dados.py
pause
