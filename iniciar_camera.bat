@echo off
chcp 65001 >nul
cd /d "%~dp0"
setlocal EnableDelayedExpansion

set "PYTHON_EXE=python"

REM 1. Verifica se o Python real esta instalado (ignora atalho da Microsoft Store)
python -c "import sys" >nul 2>&1
if not errorlevel 1 goto :check_deps

if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    set "PYTHON_EXE=%LocalAppData%\Programs\Python\Python312\python.exe"
    goto :check_deps
)

echo [SETUP] Python nao encontrado. Instalando Python 3.12 automaticamente...
where winget >nul 2>&1
if not errorlevel 1 (
    winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
)

if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    set "PYTHON_EXE=%LocalAppData%\Programs\Python\Python312\python.exe"
    goto :check_deps
)

echo [SETUP] Baixando instalador oficial do Python 3.12...
powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile '%TEMP%\python_installer.exe'"
if exist "%TEMP%\python_installer.exe" (
    "%TEMP%\python_installer.exe" /passive PrependPath=1 Include_test=0
    del "%TEMP%\python_installer.exe" >nul 2>&1
)

if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
    set "PYTHON_EXE=%LocalAppData%\Programs\Python\Python312\python.exe"
    goto :check_deps
)

echo [ERRO] Nao foi possivel instalar o Python automaticamente.
pause
exit /b 1

:check_deps
echo [1/4] Verificando bibliotecas Python...
"%PYTHON_EXE%" -c "import torch, torchvision, cv2, mediapipe, numpy, scipy, PIL, sklearn, pygame" >nul 2>&1
if errorlevel 1 (
    echo [SETUP] Instalando dependencias de requirements.txt...
    "%PYTHON_EXE%" -m pip install --upgrade pip
    "%PYTHON_EXE%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERRO] Falha ao instalar dependencias.
        pause
        exit /b 1
    )
)

echo [2/4] Verificando modelo do MediaPipe (hand_landmarker.task)...
if not exist "modelos" mkdir "modelos"
if not exist "modelos\hand_landmarker.task" (
    if exist "kit_coleta_amigos\hand_landmarker.task" (
        copy /Y "kit_coleta_amigos\hand_landmarker.task" "modelos\hand_landmarker.task" >nul
    ) else (
        echo [SETUP] Baixando hand_landmarker.task...
        powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task' -OutFile 'modelos\hand_landmarker.task'"
    )
)

echo [3/4] Verificando arquivos de audio (sons/)...
if not exist "sons\C_maior.wav" (
    echo [SETUP] Gerando audios sintetizados...
    "%PYTHON_EXE%" src\gerar_sons.py
) else if not exist "sons\orgao\C_maior.wav" (
    echo [SETUP] Gerando timbres adicionais...
    "%PYTHON_EXE%" src\gerar_sons.py
)

echo [4/4] Verificando modelo treinado da IA (modelos\hand_cnn.pth)...
if not exist "modelos\hand_cnn.pth" (
    echo [SETUP] Modelo nao encontrado. Executando treinamento automatico...
    "%PYTHON_EXE%" src\treinar.py
    if errorlevel 1 (
        echo [ERRO] Falha ao treinar o modelo.
        pause
        exit /b 1
    )
)

echo.
echo Tudo pronto! Iniciando o Gerador de Acordes...
"%PYTHON_EXE%" src\app_webcam.py

if errorlevel 1 (
    echo.
    echo Ocorreu um erro ao iniciar a camera. Verifique se a webcam esta conectada e livre.
    pause
)
