@echo off
rem ==================================================================================================================
rem  tierlm: starts the server and opens the web page, where you choose your model. tierlm picks the hardware itself.
rem  Close this window (or press Ctrl+C) to stop tierlm.
rem  To change a setting: right-click this file, Edit, change it below, save, then double-click it.
rem  From the command line instead (one model loaded at start, no browser): start-tierlm-console.bat, or docs\CONSOLE.md
rem ==================================================================================================================
setlocal
cd /d "%~dp0"

rem ---------------------------------------------- SETTINGS --------------------------------------------------------
rem  PORT      the page's address is http://127.0.0.1:PORT. Change it when another program uses 8040, or to run a
rem            second tierlm. For one start only, from a console: start-tierlm.bat 1234
rem  DETAILED  yes: more detail in this window, for tracking down a problem (the engine's own lines, each request)
rem  SAVE_LOG  yes: also save this window's text to a new file in the logs folder, to send in with a problem report
rem            (start-tierlm-with-log.bat starts tierlm with both of these on, and this file's port)

set "PORT=8040"
if not defined DETAILED set "DETAILED=no"
if not defined SAVE_LOG set "SAVE_LOG=no"
rem ----------------------------------------------------------------------------------------------------------------

if not "%~1"=="" set "PORT=%~1"
set "LOGARGS="
if /i "%DETAILED%"=="yes" set "LOGARGS=%LOGARGS% --detailed-log"
if /i "%SAVE_LOG%"=="yes" set "LOGARGS=%LOGARGS% --log-file auto"
echo.
echo  Starting tierlm...
echo  Your browser will open http://127.0.0.1:%PORT% in a few seconds.
echo  Choose your model there. Keep this window open while you use tierlm.
echo.
start "" /b cmd /c "ping -n 4 127.0.0.1 >nul & start http://127.0.0.1:%PORT%"
rem The models folder defaults to "models" here; choosing another one on the page is remembered
rem in tierlm-settings.json.
"%~dp0tierlm-server.exe" --web web --port %PORT%%LOGARGS%
echo.
echo  tierlm has stopped. If it stopped straight away, the message above says why.
if /i "%SAVE_LOG%"=="yes" (
  echo  This window's text is saved in the logs folder ^(the newest file^), which opens now.
  start "" explorer "%~dp0logs"
)
pause
