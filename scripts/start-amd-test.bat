@echo off
rem tierlm AMD TEST: the engine on a Radeon RX 9070-family card, for one test run.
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
echo    1  The new way: the card's memory kept within Windows' limit (start with this one)
echo    2  Like 1, on AMD's other driver path. If it doesn't start, use 1
echo    3  Like 1, with fewer and larger steps for the card
echo    4  Like 1, timing every stage of a reply: slower, for the numbers only
echo    5  As the last test was, all of it: only if 1 wrote nonsense or stopped
echo.
choice /c 12345 /n /t 30 /d 1 /m " Press 1 to 5 (1 starts by itself in 30 seconds): "
set "PICK=%errorlevel%"
rem Every choice writes to the log what the card takes for the engine's smallest steps and where a reply's time goes. Nothing of it changes the text.
set "TIERLM_Q4X_MEM_LOG=1"
set "TIERLM_Q4X_PROBE=1"
set "TIERLM_Q4X_GAPS=1"
set "TIERLM_ROOM_LOG=1"
set "LOG=logs\amd-test-%PICK%.txt"
rem 1 to 4 keep the card's memory under Windows' budget for this program with 1.1 GB spare on a 16 GB card, queue small copies and hand work over
rem without waiting: the program does that by itself on AMD now. 5 turns all of it off again.
if "%PICK%"=="5" set "TIERLM_FREE_WINDOWS=0"
if "%PICK%"=="5" set "TIERLM_APPS_MB=512"
if "%PICK%"=="5" set "TIERLM_LEND_MARGIN_MB=512"
if "%PICK%"=="5" set "TIERLM_AMD_KICK=0"
if "%PICK%"=="5" set "TIERLM_AMD_STAGE=0"
if "%PICK%"=="5" set "TIERLM_AMD_COPY_KB=0"
if "%PICK%"=="5" goto start
rem 1 to 4: long prompts on the matrix units, streamed, with the attention there too, and 0.9.17's reply steps that need no NVIDIA hardware
rem (HC_READ, EXP2, ROUTER2 and DENSE2 stay NVIDIA's own)
set "TIERLM_Q4X_PREFILL_TC=1"
set "TIERLM_Q4X_PREFILL_STREAM=1"
set "TIERLM_Q4X_PREFILL_STREAM_CUT=1"
set "TIERLM_Q4X_PREFILL_ATT_ST=1"
set "TIERLM_Q4X_GDN_ONE=1"
set "TIERLM_Q4X_TAPS_ONE=1"
set "TIERLM_Q4X_COMMIT_ASYNC=1"
set "TIERLM_Q4X_GROUP=1"
set "TIERLM_Q4X_PLAN_FAST=1"
set "TIERLM_Q4X_PICKS=1"
rem 1, 2 and 4: the stream mixers in two launches (engine\families\qwen4exp\q4x_hc_st.cuh), as test 5's choice 1: 713 launches a check
set "FEW=0"
if "%PICK%"=="3" set "FEW=1"
if "%FEW%"=="0" set "TIERLM_Q4X_HC_ST=1"
rem 3: a mixer and DeltaNet's middle as one launch each, the shared expert in the experts' two launches, and a lighter wait for the processor's
rem experts: 444 launches a check for 713. Measured on a built-in Radeon: a launch takes AMD's driver under a microsecond, so little is expected of it.
if "%FEW%"=="1" set "TIERLM_Q4X_HC_FUSED=1"
if "%FEW%"=="1" set "TIERLM_Q4X_GDN_MID=1"
if "%FEW%"=="1" set "TIERLM_MBX_CLOCK=32"
if "%FEW%"=="1" set "TIERLM_Q4X_SHARED_SPLIT=1"
rem 2: ROCm's second way to the card on Windows (its Linux one), which plays a recorded list from ready-made packets. Off in ROCm by default; never run by us.
if "%PICK%"=="2" set "GPU_ENABLE_PAL=0"
rem 4: every stage of a reply timed (the check is then not played from a recorded list: slower)
if "%PICK%"=="4" set "TIERLM_Q4X_PROF=32"
:start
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
