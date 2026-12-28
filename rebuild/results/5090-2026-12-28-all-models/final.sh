cd /c/dev/referee/n1227
echo "[super, 6 GB held]"; python pin/hold.py 6 400 & H=$!; sleep 5; python pin/pin-ca.py 1 super; kill $H; wait $H 2>/dev/null; mv pin/super-on-0 pin/final-super-1; sleep 25
echo "[super, 6 GB held, page file not asked for more]"; python pin/hold.py 6 400 & H=$!; sleep 5; CA=2 python pin/pin-ca.py 1 super; kill $H; wait $H 2>/dev/null; mv pin/super-on-0 pin/final-super-2; sleep 25
echo "[flash iq3]"; python C:/dev/tierlm-rebuild/rebuild/referee/every-model.py C:/dev/referee/n1227/pin/final-flash C:/dev/referee/n1227/cand/server-pin.exe flash-iq3 | cut -c1-420
bash pin/ev8f.sh; echo FINALDONE
