# build.sh EXE "FLAGS" [EXE "FLAGS" ...] : variants of i8o_gpu.cu, one after another (no card used)
while [ $# -ge 2 ]; do NVFLAGS="$2" cmd //c "C:\\dev\\tierlm-rebuild\\engine\\kernels\\tests\\i8o_gpu.bat C:\\dev\\referee\\i8-accuracy $1" 2>&1 | grep -i "error\|fatal"; ls -la /c/dev/referee/i8-accuracy/$1.exe | cut -c30-; shift 2; done
