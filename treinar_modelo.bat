@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo Iniciando o treinamento da IA (HandCNN)...
echo As imagens em kit_coleta_amigos\Dados_Coletados serao usadas automaticamente.
echo.
python src\treinar.py

echo.
if errorlevel 1 (
    echo [ERRO] Ocorreu um problema durante o treinamento.
) else (
    echo Treinamento concluido! Modelo salvo em modelos\hand_cnn.pth
)
pause
