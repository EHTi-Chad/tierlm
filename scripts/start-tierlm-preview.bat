@echo off
rem tierlm PREVIEW: the new ggml-free engine for the models listed in README-FIRST.txt. Other models run as in tierlm today.
rem Runs on port 8041 unless you change it below, so it can't clash with your normal tierlm on 8040. Close this window to stop it.
setlocal
cd /d "%~dp0"
rem The port: change 8041 here, or give it when starting:  start-tierlm-preview.bat 1234
set "PORT=8041"
if not "%~1"=="" set "PORT=%~1"
set "TIERLM_ENGINE=2"
set "TIERLM_Q4X_HC_READ=1"
set "TIERLM_Q4X_EXP2=1"
set "TIERLM_Q4X_ROUTER2=1"
set "TIERLM_Q4X_DENSE2=1"
set "TIERLM_Q4X_Q8S=0"
rem (the number of guesses a check picked by what each costs on this card; =0 or leave it out: as before)
set "TIERLM_DRAFT_COST=1"
rem (the log says how the card's spare memory is lent to experts)
set "TIERLM_LEND_LOG=1"
rem Long prompts by the new engine too (off: the old engine reads them). To try it, take away "rem" on the next line: it keeps
rem about 0.6 GB more of the card for Qwen4 when some of its experts are in RAM, so replies can be a little slower.
rem set "TIERLM_Q4X_PREFILL=1"
echo.
echo  tierlm PREVIEW with the new engine. Your browser opens http://127.0.0.1:%PORT% in a few seconds.
echo  README-FIRST.txt lists the models the new engine runs. The window shows "engine: replies run the ggml-free ... step" when it's on.
echo.
start "" /b cmd /c "ping -n 4 127.0.0.1 >nul & start http://127.0.0.1:%PORT%"
if not exist logs mkdir logs
tierlm-server.exe --web web --port %PORT% --detailed-log --log-file "logs\preview.txt"
pause
