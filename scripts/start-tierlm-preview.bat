@echo off
rem tierlm PREVIEW: tierlm's own engine, for the models listed in README-FIRST.txt.
rem Runs on port 8041 unless you change it below, so it can't clash with your normal tierlm on 8040. Close this window to stop it.
setlocal
cd /d "%~dp0"
rem The port: change 8041 here, or give it when starting:  start-tierlm-preview.bat 1234
set "PORT=8041"
if not "%~1"=="" set "PORT=%~1"
rem (the log says how the card's spare memory is lent to experts)
set "TIERLM_LEND_LOG=1"
rem Prompts are read by the new engine, models that spill to RAM and the SSD included. When much of a model is on the SSD they are read
rem 16 tokens at a time, because replies are faster that way. To read those at once too, take away "rem" on the next line
rem (long prompts faster, replies slower). 0 instead of 1: 16 at a time for every model that uses the RAM pool.
rem set "TIERLM_POOL_PREFILL=1"
echo.
echo  tierlm PREVIEW with the new engine. Your browser opens http://127.0.0.1:%PORT% in a few seconds.
echo  README-FIRST.txt lists the models the new engine runs. 
echo.
start "" /b cmd /c "ping -n 4 127.0.0.1 >nul & start http://127.0.0.1:%PORT%"
if not exist logs mkdir logs
"%~dp0tierlm-server.exe" --web web --port %PORT% --detailed-log --log-file "logs\preview.txt"
set "CODE=%ERRORLEVEL%"
if not "%CODE%"=="0" echo.& echo  tierlm stopped by itself, code %CODE%. Please send this number and the file in the logs folder back.
pause
