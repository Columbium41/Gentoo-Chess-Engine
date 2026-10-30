// nnue_v3_write_random NETWORK SEED L N  (test-only)
//
// Writes a random valid weight-format v3 file (nnue::v3::random_network:
// deterministic in SEED, transformer values within the int16 overflow
// bound) with accumulator width L and N output buckets.
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>

#include "nnue/v3.hpp"
#include "nnue/weight_file.hpp"

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "usage: nnue_v3_write_random NETWORK SEED L N\n";
        return 2;
    }
    try {
        const auto seed = std::stoull(argv[2]);
        const auto size = std::stoul(argv[3]);
        const auto buckets = std::stoul(argv[4]);
        nnue::WeightFile::save_v3(
            argv[1], nnue::v3::random_network(seed, size, buckets));
    } catch (const std::exception& exception) {
        std::cerr << "nnue_v3_write_random: " << exception.what() << '\n';
        return 1;
    }
    return 0;
}
