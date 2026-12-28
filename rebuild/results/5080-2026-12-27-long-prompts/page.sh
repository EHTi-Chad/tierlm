# page.sh: ms a check through the page, old and new, small and 4K window, against no page
cd /c/dev/referee/qsa; X=C:/dev/tierlm-rebuild/build-dev/ts-7.exe; N=/c/Users/BBO/.lmstudio/.internal/utils/node.exe
export NC_WORK=C:/dev/referee/qsa/srv SECS=10 BROWSER="C:/Program Files/Google/Chrome/Application/chrome.exe" PROMPT="$(cat human.txt)"
for w in old new old new; do [ $w = old ] && D=C:/dev/referee/qsa/web-old || D=C:/dev/tierlm-rebuild/web
 echo "== page $w"; python srv.py start $X $D >/dev/null; python srv.py load draft_max=3 speculative=true lookup=-1 live_experts=false | cut -c1-50
 M1=page1; [ $w = new ] && M1=page30
 $N C:/dev/tierlm-rebuild/rebuild/referee/page-speed.mjs api $M1+1120x680 $M1+3840x2160 api $M1+3840x2160 $M1+1120x680 2>&1 | cut -c1-230; python srv.py stop >/dev/null; sleep 2; done
