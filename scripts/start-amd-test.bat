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
echo    1  With the new faster steps (start with this one)
echo    2  Without them, as in the last AMD test: to compare, or if 1 wrote nonsense or stopped
echo    3  Like 1 without the newest prompt and reply code: only if 1 wrote nonsense or stopped
echo    4  Without the card's matrix units: only if 2 wrote nonsense or stopped too
echo.
choice /c 1234 /n /t 30 /d 1 /m " Press 1, 2, 3 or 4 (1 starts by itself in 30 seconds): "
set "PICK=%errorlevel%"
set "TIERLM_Q4X_MEM_LOG=1"
rem (HC_READ, EXP2, ROUTER2 and DENSE2 are on by default for NVIDIA only: three of them need its hardware, and the router
rem  one has never run on an AMD card)
set "LOG=logs\amd-test-2-as-before.txt"
if "%PICK%"=="4" set "TIERLM_Q4X_TC=0"
if "%PICK%"=="4" set "LOG=logs\amd-test-4-plain-maths.txt"
if "%PICK%"=="1" goto faster
if not "%PICK%"=="3" goto start
:faster
rem 1 and 3: long prompts on the matrix units, and 0.9.17's reply steps that need no NVIDIA hardware (none has run on an AMD card)
set "LOG=logs\amd-test-%PICK%-faster-steps.txt"
rem    and, for 1 alone, the streamed long-prompt products and the attention on the matrix units (engine\kernels\gemm_st.cuh, attn_st.cuh)
if "%PICK%"=="1" set "TIERLM_Q4X_PREFILL_STREAM=1"
if "%PICK%"=="1" set "TIERLM_Q4X_PREFILL_STREAM_CUT=1"
if "%PICK%"=="1" set "TIERLM_Q4X_PREFILL_ATT_ST=1"
rem    and, for 1 alone, the stream mixers in two launches (engine\families\qwen4exp\q4x_hc_st.cuh)
if "%PICK%"=="1" set "TIERLM_Q4X_HC_ST=1"
set "TIERLM_Q4X_PREFILL_TC=1"
set "TIERLM_Q4X_GDN_ONE=1"
set "TIERLM_Q4X_TAPS_ONE=1"
set "TIERLM_Q4X_COMMIT_ASYNC=1"
set "TIERLM_Q4X_GROUP=1"
set "TIERLM_Q4X_PLAN_FAST=1"
set "TIERLM_Q4X_PICKS=1"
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
