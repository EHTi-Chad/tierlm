# busy.sh: is somebody compiling now? (one line for the log)
echo "   [$(date +%H:%M:%S) compilers running: $(tasklist | grep -ciE '^(nvcc|cl|cicc|cudafe[^ ]*|ninja|ptxas|clang[^ ]*|clang-cl|fatbinary|link)\.exe')]"
