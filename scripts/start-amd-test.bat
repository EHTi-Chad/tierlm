@echo off
rem tierlm AMD TEST: the new ggml-free engine on a Radeon RX 9070-family card, for one test run.
rem Runs on port 8041 unless you change it below, so it can't clash with a normal tierlm on 8040. Close this window to stop it.
rem Everything the window shows is also saved in the logs folder (it names the PC's parts and the model, not the chats).
setlocal
cd /d "%~dp0"
rem The port: change 8041 here, or give it when starting:  START-AMD-TEST.bat 1234
set "PORT=8041"
if not "%~1"=="" set "PORT=%~1"
set "PATH=%~dp0;%~dp0rocm\bin;%PATH%"
echo.
echo  tierlm AMD TEST
echo.
echo    1  The new engine (start with this one)
echo    2  The new engine without the card's matrix units: only if 1 wrote nonsense or stopped
echo    3  The old engine, to compare: only if 2 went wrong too
echo.
choice /c 123 /n /t 30 /d 1 /m " Press 1, 2 or 3 (1 starts by itself in 30 seconds): "
set "PICK=%errorlevel%"
set "TIERLM_ENGINE=2"
set "TIERLM_DRAFT_COST=1"
set "TIERLM_Q4X_MEM_LOG=1"
rem (the switches start-tierlm-preview.bat sets for NVIDIA, HC_READ, EXP2, ROUTER2 and DENSE2, stay off here: three of
rem  them need NVIDIA hardware, and the router one has never run on an AMD card)
set "LOG=logs\amd-test-1-new-engine.txt"
if "%PICK%"=="2" set "TIERLM_Q4X_TC=0"
if "%PICK%"=="2" set "LOG=logs\amd-test-2-plain-maths.txt"
if "%PICK%"=="3" set "TIERLM_ENGINE=0"
if "%PICK%"=="3" set "LOG=logs\amd-test-3-old-engine.txt"
if not exist logs mkdir logs
echo.
echo  Your browser opens http://127.0.0.1:%PORT% in a few seconds. Keep this window open during the test.
echo  README-FIRST.txt has the steps. When you're done, close the page, then press Ctrl+C here.
echo.
start "" /b cmd /c "ping -n 4 127.0.0.1 >nul & start http://127.0.0.1:%PORT%"
"%~dp0tierlm-server.exe" --web web --port %PORT% --detailed-log --log-file "%LOG%"
echo.
echo  tierlm has stopped. The log to send back is %LOG%. Its folder opens now.
start "" explorer "%~dp0logs"
pause
