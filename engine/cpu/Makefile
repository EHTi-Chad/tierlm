# tierlm engine, CPU kernels: the same build as CMakeLists.txt without cmake (g++ or clang++). make -j2
CXX ?= g++
CXXFLAGS ?= -O2 -g -std=c++20 -Wall -Wextra -Wno-unused-function
override CXXFLAGS += -I..
A2 = -mavx2 -mfma -mf16c
A5 = $(A2) -mavx512f -mavx512bw -mavx512vl -mavx512dq
B = build
OBJ = $(B)/cpu.o $(B)/worker.o $(B)/kern_scalar.o $(B)/kern_avx2.o $(B)/kern_avx2vnni.o $(B)/kern_avx512.o $(B)/kern_avx512vnni.o
HDR = cpu.h kern.inc ../quant.h
WHDR = worker.h ../include/tlm/mailbox.h ../include/tlm/relay.h ../include/tlm/cpu.h
all: $(B)/tlm_cpu_parity $(B)/tlm_cpu_bench $(B)/tlm_cpu_worker_test
$(B):
	mkdir -p $(B)
$(B)/cpu.o: cpu.cpp $(HDR) | $(B)
	$(CXX) $(CXXFLAGS) -DTLM_CPU_X86=1 -c $< -o $@
$(B)/worker.o: worker.cpp $(HDR) $(WHDR) | $(B)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(B)/kern_scalar.o: kern_scalar.cpp $(HDR) | $(B)
	$(CXX) $(CXXFLAGS) -c $< -o $@
$(B)/kern_avx2.o: kern_avx2.cpp $(HDR) | $(B)
	$(CXX) $(CXXFLAGS) $(A2) -c $< -o $@
$(B)/kern_avx2vnni.o: kern_avx2vnni.cpp $(HDR) | $(B)
	$(CXX) $(CXXFLAGS) $(A2) -mavxvnni -c $< -o $@
$(B)/kern_avx512.o: kern_avx512.cpp $(HDR) | $(B)
	$(CXX) $(CXXFLAGS) $(A5) -c $< -o $@
$(B)/kern_avx512vnni.o: kern_avx512vnni.cpp $(HDR) | $(B)
	$(CXX) $(CXXFLAGS) $(A5) -mavx512vnni -c $< -o $@
$(B)/libtlm_cpu.a: $(OBJ)
	ar rcs $@ $^
$(B)/tlm_cpu_parity: tests/parity.cpp $(B)/libtlm_cpu.a $(HDR)
	$(CXX) $(CXXFLAGS) $< $(B)/libtlm_cpu.a -lpthread -o $@
$(B)/tlm_cpu_bench: tests/bench.cpp $(B)/libtlm_cpu.a $(HDR)
	$(CXX) $(CXXFLAGS) $< $(B)/libtlm_cpu.a -lpthread -o $@
$(B)/tlm_cpu_worker_test: tests/worker_test.cpp $(B)/libtlm_cpu.a $(HDR) $(WHDR)
	$(CXX) $(CXXFLAGS) $< $(B)/libtlm_cpu.a -lpthread -o $@
test: all
	$(B)/tlm_cpu_parity 2 && $(B)/tlm_cpu_worker_test 2
clean:
	rm -rf $(B)
.PHONY: all clean test
