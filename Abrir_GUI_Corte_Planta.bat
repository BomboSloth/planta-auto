@echo off
chcp 65001 >nul
title Corte horizontal E57
cd /d "%~dp0"
echo Ejecutando desde: %CD%
echo.

where python >nul 2>&1
if %ERRORLEVEL%==0 (
    python "%~dp0planta_gui.py"
    goto :pause_end
)

where py >nul 2>&1
if %ERRORLEVEL%==0 (
    py -3 "%~dp0planta_gui.py"
    goto :pause_end
)

echo No encuentro ni "python" ni "py" en el PATH.
echo Instala Python desde https://www.python.org/ y marca la opción de agregarlo al PATH.
echo O usa el ejecutable completo que te dé el instalador, por ejemplo:
echo   %%LOCALAPPDATA%%\Python\pythoncore-3.14-64\python.exe planta_gui.py

:pause_end
pause
