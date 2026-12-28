// Replays recorded placement inputs (TIERLM_PLACEMENT_RECORD=<file>, see src/core/placement.h) through
// tierlm::place::plan_placement and compares the plan and the log lines with what the load recorded.
// Builds without ggml:  g++ -std=c++17 -O1 -I src rebuild/loader/tests/placement_replay.cpp src/core/placement.cpp
// Usage: placement_replay FILE...   (exit 0: every record plans the same; --show prints each plan)
#include "core/placement.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using namespace tierlm::place;

int main(int argc, char** argv) {
    bool show = false;
    int records = 0, bad = 0;
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]) == "--show") { show = true; continue; }
        std::ifstream f(argv[a]);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[a]); return 2; }
        std::string line, input, plan;
        std::vector<std::string> said;
        double link = -1;
        int part = 0;                                          // 0 before, 1 input, 2 after input, 3 plan
        auto finish = [&]() {
            ++records;
            Input in;
            std::string why;
            if (!read_input(input, in, why)) { std::fprintf(stderr, "%s record %d: %s\n", argv[a], records, why.c_str()); ++bad; return; }
            std::vector<std::string> got_said;
            bool asked = false;
            Io io;
            io.measure_link = [&] { asked = true; return link; };
            io.say = [&](const std::string& s) { got_said.push_back(s); };
            const Plan p = plan_placement(in, io);
            const std::string again = write_plan(p);
            const bool ok_plan = again == plan, ok_said = got_said == said, ok_link = asked == (link >= 0);
            if (!ok_plan || !ok_said || !ok_link) {
                ++bad;
                std::fprintf(stderr, "%s record %d differs:%s%s%s\n", argv[a], records, ok_plan ? "" : " plan", ok_said ? "" : " log",
                             ok_link ? "" : " link");
                if (!ok_plan) std::fprintf(stderr, "--- recorded\n%s--- now\n%s", plan.c_str(), again.c_str());
            }
            // the input survives a write/read round trip unchanged
            Input in2;
            if (!read_input(write_input(in), in2, why) || write_input(in2) != write_input(in)) {
                ++bad; std::fprintf(stderr, "%s record %d: input round trip differs\n", argv[a], records);
            }
            if (show) std::printf("%s", again.c_str());
            input.clear(); plan.clear(); said.clear(); link = -1;
        };
        while (std::getline(f, line)) {
            if (line == "tierlm-placement-input 1") part = 1;
            if (part == 1) { input += line + "\n"; if (line == "end") part = 2; continue; }
            if (part == 2) {
                if (line.compare(0, 5, "link ") == 0) { link = std::atof(line.c_str() + 5); continue; }
                if (line.compare(0, 4, "say ") == 0) { said.push_back(line.substr(4) + "\n"); continue; }
                if (line == "tierlm-placement-plan 1") part = 3;
            }
            if (part == 3) { plan += line + "\n"; if (line == "end") { finish(); part = 0; } }
        }
    }
    std::printf("placement replay: %d records, %d differ\n", records, bad);
    return bad || !records ? 1 : 0;
}
