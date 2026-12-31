@echo off
rem tierlm TEST: card memory left for other programs. 1: as released; 2: 300 MB kept, and experts given back while another program needs the room.
rem Runs on port 8041 unless you change it below, so it can't clash with a normal tierlm on 8040. Close this window to stop it.
rem Everything the window shows is also saved in the logs folder (it names the PC's parts and the model, not the chats).
setlocal
cd /d "%~dp0"
rem The port: change 8041 here, or give it when starting:  START-TEST.bat 1234
set "PORT=8041"
if not "%~1"=="" set "PORT=%~1"
echo.
echo  tierlm TEST: card memory left for other programs
echo.
echo    1  As in 0.9.17: 512 MB is left for other programs (start with this one)
echo    2  New: 300 MB is left, and tierlm makes room when another program needs more
echo.
choice /c 12 /n /m " Press 1 or 2: "
set "PICK=%errorlevel%"
rem (the log says how the card's spare memory is lent to experts, and given back)
set "TIERLM_LEND_LOG=1"
rem Each choice has a folder of its own: a load notes how much memory to keep for the next one, and the experts it learns
set "DATA=choice-1"
set "LOG=logs\room-test-1-as-released.txt"
if not "%PICK%"=="2" goto start
set "DATA=choice-2"
set "LOG=logs\room-test-2-makes-room.txt"
set "TIERLM_APPS_MB=300"
set "TIERLM_LEND_GIVE=1"
:start
if not exist "%DATA%" mkdir "%DATA%"
rem (the settings made with choice 1 are there for choice 2 too)
if "%PICK%"=="2" if not exist "choice-2\tierlm-settings.json" if exist "choice-1\tierlm-settings.json" copy /y "choice-1\tierlm-settings.json" "choice-2\" >nul
if not exist logs mkdir logs
echo.
echo  Your browser opens http://127.0.0.1:%PORT% in a few seconds. Keep this window open during the test.
echo  README-FIRST.txt has the steps. When you're done, close the page, then press Ctrl+C here.
echo.
start "" /b cmd /c "ping -n 4 127.0.0.1 >nul & start http://127.0.0.1:%PORT%"
"%~dp0tierlm-server.exe" --web web --port %PORT% --settings "%DATA%\tierlm-settings.json" --detailed-log --log-file "%LOG%"
echo.
echo  tierlm has stopped. The log to send back is %LOG%.
pause
