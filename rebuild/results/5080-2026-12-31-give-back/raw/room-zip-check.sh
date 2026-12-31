# room-zip-check.sh: unpack the room-test zip; its choices, page and private data; then one reply on the card with its own program, interrupted by another program
Z=/c/dev/tierlm-rebuild/dist/tierlm-0.9.17-room-test1-windows-nvidia.zip; D=/c/dev/referee/room-check; mkdir -p $D; rm -rf $D/t; mkdir $D/t
python -I - "$(cygpath -m $Z)" "$(cygpath -m $D/t)" <<'P'
import sys,zipfile
z=zipfile.ZipFile(sys.argv[1]); print('damaged file:',z.testzip()); z.extractall(sys.argv[2]); print(len(z.namelist()),'files')
P
cd $D/t; ls; head -3 README-FIRST.txt; grep -c "@VER@" README-FIRST.txt
python - <<'P'
s=open('START-TEST.bat',newline='').read(); a=s.index('start "" /b'); b=s.index('"%~dp0tierlm-server.exe"'); e=s.index('\n',b)
s=s[:a]+'set TIERLM\r\necho RUNS '+s[b:e].replace('%~dp0','').strip()+'\r\ndir /b "%DATA%"\r\n'
s=s.replace('cd /d "%~dp0"','cd /d "C:\\dev\\referee\\room-check\\dry"')
open('C:/dev/referee/room-check/choices.bat','w',newline='').write(s)
P
rm -rf $D/dry; mkdir $D/dry
echo "== choice 1"; printf 1 | cmd //c 'C:\dev\referee\room-check\choices.bat' 2>&1 | grep "^TIERLM\|^RUNS"; echo '{"made_by":"choice 1"}' > $D/dry/choice-1/tierlm-settings.json; echo note > $D/dry/choice-1/a-note
echo "== choice 2"; printf 2 | cmd //c 'C:\dev\referee\room-check\choices.bat' 2>&1 | grep "^TIERLM\|^RUNS\|json\|a-note"; cat $D/dry/choice-2/tierlm-settings.json
echo '{"changed":"in 2"}' > $D/dry/choice-2/tierlm-settings.json; printf 2 | cmd //c 'C:\dev\referee\room-check\choices.bat' >/dev/null 2>&1; echo "settings of 2 kept: $(cat $D/dry/choice-2/tierlm-settings.json)"
echo "-- switch in the program: $(grep -c TIERLM_LEND_GIVE tierlm-server.exe)"; echo "-- private data"; grep -rlaiE "chad\.jameson|gmail\.com|Users.BBO|nvapi-|hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}" . | head
mkdir -p choice-2 logs; ./tierlm-server.exe --web web --port 8043 --settings "choice-2\\tierlm-settings.json" --log-file "logs\\x.txt" > $D/server.txt 2>&1 & P=$!
for i in $(seq 1 30); do curl -s -o $D/page.html -w "page %{http_code} %{size_download} bytes\n" http://127.0.0.1:8043/ | grep "page 200" && break; sleep 1; done; kill $P; head -4 $D/server.txt | cut -c1-160
sed 's#^cd /c/dev/tierlm-rebuild; X=[^;]*;#cd /c/dev/tierlm-rebuild; X=C:/dev/referee/room-check/t/tierlm-server.exe;#' /c/dev/referee/give.sh > $D/give.sh; grep -c "room-check/t" $D/give.sh
bash $D/give.sh zip2 TIERLM_LEND_LOG=1,TIERLM_LEND_GIVE=1,TIERLM_APPS_MB=300 704 8 "" 3000 | grep -v "address range\|96 experts\|48 experts"
