tierlm @VER@: AMD TEST of the new engine, for Radeon RX 9070 XT, 9070 and 9070 GRE

The second AMD test. It replaces the 0.9.17-amd-test1 to test4 zips, if you have one. The first test wrote 88 tok/s on
an RX 9070 XT but read prompts slowly. This one has new, faster steps for replies and for prompts, short and long. They have
never run on an AMD card: they may write nonsense, stop, or not be faster. That is a useful result too, so please send it back
all the same.

You need: Windows 10 or 11, a recent Adrenalin driver, 32 GB of RAM, and a Qwen4-35B-A3B file from Unsloth on Hugging Face
(the UD-IQ4_XS you used last time is best, so the two tests can be compared).
  Please don't use an NVFP4 file: those are for NVIDIA's RTX 50 cards. No drafter file is needed.

THE TEST
1. Unzip into a new folder, not over your normal tierlm. Close games and other heavy programs.
2. Double-click START-AMD-TEST.bat and press 1. Your browser opens the page.
3. Choose your models folder and the model. Set: context memory 16-bit, context 128K. Tick "Keep the busiest experts in VRAM"
   and "Let the VRAM experts follow the conversation". Load it. The first load may run twice while it measures the card.
4. Ask these, each in a new chat, and let each reply finish. After each, click "Copy one line" next to the speed and keep it:
     a) Write a complete Python command line todo app with argparse, a JSON file store, due dates and unit tests.
     b) Write me a 1000 word essay about whales.
     c) A LONG PROMPT: paste a long text, 10,000 words or more, and ask for a summary in five sentences.
5. Close the window, start again, press 2 (as in the last test), and repeat step 4 with the same questions.
6. Only if 1 wrote nonsense or stopped: start again, press 3 (without the newest steps), and ask the same questions.
7. Only if 2 wrote nonsense or stopped as well: start again and press 4.

PLEASE SEND BACK
1. Do the replies read correctly? Yes or no for each. If not, copy a few lines of the text.
2. The copied line of each reply, and which choice it was (1, 2, 3 or 4).
3. The log: every file in the logs folder. It names your PC's parts, folders and the model, not what you write in chats.

The copied line now shows all the memory tierlm uses: VRAM, RAM and SSD. Pictures have never been tried on an AMD card: text
chats first.
