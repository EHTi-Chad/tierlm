tierlm @VER@: AMD TEST of the new engine, for Radeon RX 9070 XT, 9070 and 9070 GRE

The new engine has never run on an AMD card. You are the first. It may write nonsense or stop: that is a useful result
too, so please send it back all the same.

You need: Windows 10 or 11, a recent Adrenalin driver, and one model:
  nvidia-Qwen4-35B.NVFP4.gguf (46 GB), NVIDIA's Qwen4-35B-A3B NVFP4, with its DFlash2 folder beside it.
  64 GB of RAM is comfortable. 32 GB has not been tried with this build.
  IQ3 and IQ2 files are no use for this test: they run on the old engine.

THE TEST
1. Unzip into a new folder, not over your normal tierlm. Close games and other heavy programs.
2. Double-click START-AMD-TEST.bat and press 1. Your browser opens the page.
3. Choose your models folder and the model. Set: context memory 16-bit, context 64K. Tick "Keep the busiest experts in
   VRAM" and "Let the VRAM experts follow the conversation". Load it. The first load may run twice while it measures the card.
4. Ask these, each in a new chat, and let each reply finish:
     a) Write a complete Python command line todo app with argparse, a JSON file store, due dates and unit tests.
     b) Write me a 1000 word essay about whales.
5. If the text was nonsense or tierlm stopped: close the window, start again, press 2, and repeat step 4.
   If that went wrong too, once more with 3.

PLEASE SEND BACK
1. Do the replies read correctly? Yes or no for each. If not, copy a few lines of the text.
2. The specs line of each reply: the "Copy one line" button next to the newest reply's speed.
3. The log: every file in the logs folder. It names your PC's parts, folders and the model, not what you write in chats.

Reading prompts still runs on the old engine; only the replies are new.
