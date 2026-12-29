tierlm @VER@: AMD TEST of the new engine, for Radeon RX 9070 XT, 9070 and 9070 GRE

The new engine has never run on an AMD card. You are the first. It may write nonsense or stop: that is a useful result
too, so please send it back all the same.

You need: Windows 10 or 11, a recent Adrenalin driver, and these models from Unsloth on Hugging Face:
  TEST A  Qwen4-35B-A3B UD-IQ3_XXS: both files, 27 GB together, in one folder. Part of it sits in RAM, so 32 GB of RAM.
  TEST B  Gemma 4 E4B, the file gemma-4-E4B-it-Q4_K_M.gguf (5 GB). It fits on the card. Only if you have time after A.
  Please don't use an NVFP4 file: those are for NVIDIA's RTX 50 cards. No drafter file is needed.

THE TEST (first A, then the same with B if you have time)
1. Unzip into a new folder, not over your normal tierlm. Close games and other heavy programs.
2. Double-click START-AMD-TEST.bat and press 1. Your browser opens the page.
3. Choose your models folder and the model (for A the file ending in 00001-of-00002). Set: context memory 16-bit, context 128K.
   For A tick "Keep the busiest experts in VRAM" and "Let the VRAM experts follow the conversation". Load it. The first load
   may run twice while it measures the card.
4. Ask these, each in a new chat, and let each reply finish:
     a) Write a complete Python command line todo app with argparse, a JSON file store, due dates and unit tests.
     b) Write me a 1000 word essay about whales.
5. If the text was nonsense or tierlm stopped: close the window, start again, press 2, and repeat step 4.

PLEASE SEND BACK
1. Do the replies read correctly? Yes or no for each. If not, copy a few lines of the text.
2. The specs line of each reply: the "Copy one line" button next to the newest reply's speed.
3. The log: every file in the logs folder. It names your PC's parts, folders and the model, not what you write in chats.

Everything runs on the new engine, long prompts too. Pictures have never been tried on an AMD card: text chats first.
