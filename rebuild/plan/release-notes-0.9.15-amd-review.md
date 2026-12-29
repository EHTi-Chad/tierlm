**A test build for the Radeon RX 9070 XT, 9070 and 9070 GRE. It isn't a normal release.**

This is tierlm 0.9.15 built for AMD (ROCm). The new engine has never run on an AMD card before, so it may write wrong text, stop, or be slow. If it does, that's a useful result too: please send it back.

For everyday use on AMD, stay with [0.9.12](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.12). NVIDIA users want [0.9.15](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.15).

### You need
- Windows 10 or 11, a recent Adrenalin driver, and 32 GB of RAM
- **Qwen4-35B-A3B UD-IQ3_XXS** from Unsloth on Hugging Face: both files, 27 GB together, in one folder
- Not an NVFP4 file: those are for NVIDIA's RTX 50 cards

ROCm's files are in the zip, so there is nothing else to install.

### The test
1. Unzip into a new folder, not over your normal tierlm.
2. Double-click `START-AMD-TEST.bat` and press 1. Your browser opens the page.
3. Follow `README-FIRST.txt`: it has the settings and two prompts to try.
4. If the text is nonsense or tierlm stops, start it again, press 2, and repeat.

Text chats first, please: pictures have never been tried on an AMD card.

### Please send back
- Do the replies read correctly? If not, a few lines of the text.
- Each reply's specs line (the "Copy one line" button next to its speed).
- Every file in the `logs` folder. The logs name your PC's parts, folders and the model, not what you write in chats.

### What was checked
It compiles for the RX 9070 family, and the program starts and opens its page on a PC without an AMD card. No model has run with it on an AMD card.
