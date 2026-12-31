tierlm @VER@: TEST of card memory left for other programs, for an NVIDIA card with 8 GB

tierlm fills the graphics card with experts and leaves 512 MB for other programs. When a program needs more than that during a
reply, the reply can get much slower. Choice 2 leaves 300 MB, so more experts fit, and gives experts back while another program
needs the room. On an RTX 5080 (16 GB) such a reply ran at 218 to 234 tok/s with it, 127 to 139 without. An 8 GB card has not
been tried: this test is for that.

THE TEST (about 15 minutes)
1. Unzip into a new folder, not over your normal tierlm. Close your normal tierlm, games and videos.
2. Double-click START-TEST.bat and press 1. Your browser opens the page.
3. Choose your models folder and load the model with the settings you normally use on this PC (Qwen4 UD-IQ3_XXS, 128K, 8-bit
   context memory). Choice 2 gets the same settings by itself.
4. Warm up, with nothing else open: in a new chat, ask
     Write a complete Python command line todo app with argparse, a JSON file store, due dates, priorities, search and unit tests.
5. QUIET: ask the same in a new chat. When it's done, click "Copy one line" next to the speed and keep it.
6. BUSY: ask the same in a new chat. About 10 seconds into the reply, start a game (or a 4K video in the browser) and leave it
   running until the reply is done. Keep the copied line. Note which program it was.
7. Close the game. Close the START-TEST window, start it again, press 2, load the model, and do steps 4, 5 and 6 with the same
   game or video.

PLEASE SEND BACK
1. The four copied lines: 1 quiet, 1 busy, 2 quiet, 2 busy.
2. Do the replies read correctly? Did the game or video stutter more with 1 or with 2?
3. Both files in the logs folder. They name the PC's parts, folders and the model, not what you write in chats.
