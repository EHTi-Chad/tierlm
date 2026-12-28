#!/bin/bash
# Text check beside the run-time test: the moved functions' bodies equal the old ones, apart from the renames
# (candidates -> sampling_candidates, Speculator::draw/prob_of -> draw_weighted/prob_of, rng_ -> rng) and comments.
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd)
norm() { sed -e 's://.*$::' -e 's/^static //' -e 's/[[:space:]]\+/ /g' -e 's/^ //' -e 's/ $//' | grep -v '^$'; }
a=$(sed -n '/^static std::vector<std::pair<float, int32_t>> candidates/,/^std::vector<std::pair<int32_t, float>> distribution/p' "$here/old_server_sampler.cpp" | sed 's/candidates(/sampling_candidates(/' | norm)
b=$(sed -n '/^std::vector<std::pair<float, int32_t>> sampling_candidates/,/^std::vector<std::pair<int32_t, float>> distribution/p' "$root/src/sampler.cpp" | norm)
if [ "$a" = "$b" ]; then echo "sampler bodies: identical text"; else echo "sampler bodies differ:"; diff <(echo "$a") <(echo "$b"); exit 1; fi
