# NemoChonk's tests on the 5090 PC

| File | What |
|---|---|
| nc.py | a test server on port 8043 with its own settings: load, timed replies, stop |
| ballast.py | locks N GB of RAM, so this PC looks like the 5080 one (32 GB); ends when `ballast.stop` appears beside it |
| acc.sh, nll.py, text.txt | accuracy, word by word, against the old engine |
| mtp_ref.py | the MTP block worked out exactly on the processor, to check the engine's |
| sim.py | expert layouts on recorded picks, before building one |

Data outside the repo: `C:\dev\referee\nemochonk-data` (recorded picks, learned experts to start every comparison from, the
old engine's predictions). nc.py and acc.sh were tidied up from working scripts on Dec 22 and **not run since**.
