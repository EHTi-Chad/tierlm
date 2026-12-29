@echo off
rem exact.bat NAME MODEL : the exact answer for x-NAME.txt, at low priority (other agents time on the card)
cd /d C:\dev\referee\i8-families\w
set EXACT=exact-%1.bin
start /low /b /wait C:\dev\referee\i8-families\bin\plain_ref.exe %2 x-%1.txt > exact-%1.log 2>&1
