@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Primero sigue los pasos de instalacion del README.md para crear el entorno e instalar dependencias.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
streamlit run app.py
