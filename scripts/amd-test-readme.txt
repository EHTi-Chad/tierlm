tierlm @VER@: AMD TEST of the new engine, for Radeon RX 9070 XT, 9070 and 9070 GRE

The fourth AMD test. It replaces every 0.9.17-amd-test zip you have, test 6 too. Test 5 wrote 47.5 tok/s on an RX 9070 XT
at 256K, far less than the card can do. Test 6 kept tierlm under the memory limit Windows sets for one program. This one adds:
  - AMD's driver kept the memory tierlm gave back after a long prompt, so later prompts could be read slowly. It should not any more.
  - Two of our card programs read their numbers one at a time on a Radeon. Choice 1 uses others in their place, choice 2 doesn't.
It has never run on an RX 9070: it may still stop or not be faster. That is a useful result too, so please send it back.

You need: Windows 10 or 11, a recent Adrenalin driver, 32 GB of RAM, and a Qwen4-35B-A3B file from Unsloth on Hugging Face
(the UD-IQ4_XS you used last time is best, so the tests can be compared).
  Please don't use an NVFP4 file: those are for NVIDIA's RTX 50 cards. No drafter file is needed.

THE TEST
1. Unzip into a new folder, not over your normal tierlm. Close games and other heavy programs.
2. Double-click START-AMD-TEST.bat and press 1. Your browser opens the page.
3. Choose your models folder and the model. Set: context memory 8-bit, context 256K, as in your last test. Tick "Keep the
   busiest experts in VRAM" and "Let the VRAM experts follow the conversation". Load it. The first load may run twice
   while it measures the card.
4. Ask these, each in a new chat, and let each reply finish. After each, click "Copy one line" next to the speed and keep it:
     a) Write a complete Python command line todo app with argparse, a JSON file store, due dates and unit tests.
     b) Write me a 1000 word essay about whales.
     c) Paste a long text (five pages or more) and ask for a summary. Then do it once more in another new chat.
5. Close the window, start again, press 2, and repeat steps 3 and 4.
6. If you have time: the same with 3. It uses another path of AMD's driver, which may not start on your PC: then skip it.
7. If you have time: the same with 1 once more, at context memory 16-bit and context 128K.
8. If you have time: press 4 and ask question a) only. It is slow on purpose: it times every stage.
9. Only if 1 wrote nonsense or stopped: press 5 and ask the same questions. 5 is the old way, slow.

While a reply is written in step 4, a look at Task Manager helps a lot: Performance, GPU. Please note "Dedicated GPU
memory" and "Shared GPU memory" (two numbers each). "Shared GPU memory" should stay near zero now: if it doesn't, say so.

PLEASE SEND BACK
1. Do the replies read correctly? Yes or no for each. If not, copy a few lines of the text.
2. The copied line of each reply, and which choice it was (1 to 5).
3. The two Task Manager numbers, if you noted them.
4. The log: every file in the logs folder. It names your PC's parts, folders and the model, not what you write in chats.
   This time the log is what matters most: it holds the measurements.

Pictures have never been tried on an AMD card: text chats first.
