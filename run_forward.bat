@echo off
rem Forward test NQ: parte in background, senza finestra.
rem Avanzamento e risultato si leggono in data\forward_run.log e data\forward_stato.json
rem Per vederlo lavorare a video: python scripts\61_forward_test.py
cd /d "%~dp0"
where pythonw >nul 2>nul
if errorlevel 1 (
    start "" /min cmd /c python scripts\61_forward_test.py --automatico
) else (
    start "" pythonw scripts\61_forward_test.py --automatico
)
echo Forward test avviato in background. Risultato in data\forward_run.log
ping -n 3 127.0.0.1 >nul
