// nnue_v3_eval NETWORK FENS_FILE
// nnue_v3_eval --build-info
//
// Parity helper for weight format v3 (docs/nnue-v3-format.md section 6):
// loads NETWORK through the engine loader and prints, for every non-empty
// line of FENS_FILE, the exact integer `out` of spec section 5 and the
// runtime value (out / 8128.0f * output_scale, as %.9g), tab-separated.
// Each position is a fresh refresh of both perspectives. Errors go to
// stderr with exit status 1 (2 for usage).
//
// `--build-info` prints only the build identity, in the TSV schema of the
// v1/v2 parity helpers (record_type, key, value, unit, status, details):
// metadata rows helper, build_type, build_identity (the same value the
// engine reports as `info string build type T identity H`), compiler, and
// runtime_sources when the build has them. parity_v3 records it so the gate
// can require the helper and the engine to come from one build.
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <variant>

#include "chess/build_info.hpp"
#include "chess/fen.hpp"
#include "nnue/nnue.hpp"
#include "nnue/v3.hpp"
#include "nnue/weight_file.hpp"
#if __has_include("chess/parity_build_info.hpp")
#include "chess/parity_build_info.hpp"
#define NNUE_V3_EVAL_HAS_RUNTIME_SOURCES 1
#endif

namespace {

void emit(std::string_view key, std::string_view value, std::string_view unit) {
    std::cout << "metadata\t" << key << '\t' << value << '\t' << unit
              << "\tpass\t\n";
}

std::string compiler() {
#if defined(__clang__)
    return "clang " + std::string(__clang_version__);
#elif defined(__GNUC__)
    return "gcc " + std::string(__VERSION__);
#elif defined(_MSC_VER)
    return "msvc " + std::to_string(_MSC_VER);
#else
    return "unknown";
#endif
}

int print_build_info() {
    std::cout << "record_type\tkey\tvalue\tunit\tstatus\tdetails\n";
    emit("helper", "nnue_v3_eval", "id");
    emit("build_type", chess::build_info::type, "build");
    emit("build_identity", chess::build_info::identity, "sha256");
    emit("compiler", compiler(), "compiler");
#ifdef NNUE_V3_EVAL_HAS_RUNTIME_SOURCES
    emit("runtime_sources", chess::parity_build_info::runtime_sources,
         "path:sha256;");
#endif
    return std::cout.flush() ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--build-info") {
        return print_build_info();
    }
    if (argc != 3) {
        std::cerr << "usage: nnue_v3_eval NETWORK FENS_FILE\n"
                     "       nnue_v3_eval --build-info\n";
        return 2;
    }
    try {
        const auto network = nnue::WeightFile::load_network(argv[1]);
        const auto* v3 = network.v3();
        if (v3 == nullptr) {
            std::cerr << "nnue_v3_eval: " << argv[1]
                      << " is not a version 3 network\n";
            return 1;
        }
        std::ifstream input(argv[2]);
        if (!input) {
            std::cerr << "nnue_v3_eval: unable to open " << argv[2] << '\n';
            return 1;
        }
        std::string line;
        std::size_t line_number = 0;
        while (std::getline(input, line)) {
            ++line_number;
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.find_first_not_of(" \t") == std::string::npos) {
                continue;
            }
            auto parsed = chess::parse_fen(line);
            if (const auto* error = std::get_if<chess::FenError>(&parsed)) {
                std::cerr << "nnue_v3_eval: line " << line_number
                          << ": invalid FEN: " << error->message << '\n';
                return 1;
            }
            const auto& position = std::get<chess::Position>(parsed);
            const std::int32_t out = nnue::v3::evaluate_out(*v3, position);
            const float runtime = nnue::v3::runtime_units(*v3, out);
            std::printf("%d\t%.9g\n", static_cast<int>(out),
                        static_cast<double>(runtime));
        }
        return std::fflush(stdout) == 0 ? 0 : 1;
    } catch (const std::exception& exception) {
        std::cerr << "nnue_v3_eval: " << exception.what() << '\n';
        return 1;
    }
}
