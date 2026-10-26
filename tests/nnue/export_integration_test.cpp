#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

#include "chess/build_info.hpp"
#include "chess/fen.hpp"
#include "chess/parity_build_info.hpp"
#include "chess/position.hpp"
#include "nnue/nnue.hpp"
#include "nnue/weight_file.hpp"
#include "uci/uci.hpp"

namespace {

constexpr std::string_view kHelperName = "nnue_export_integration_test";

void require(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

// A directory created exclusively by this process. Only this object's own
// directory is removed, so caller-supplied inputs are never written or deleted.
class OwnedTemporaryDirectory {
public:
    OwnedTemporaryDirectory() {
        std::random_device device;
        std::mt19937_64 generator(
            (static_cast<std::uint64_t>(device()) << 32U) ^
            static_cast<std::uint64_t>(
                std::chrono::steady_clock::now().time_since_epoch().count()));
        const auto base = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 128; ++attempt) {
            std::ostringstream name;
            name << "chess-engine-export-integration-" << std::hex
                 << generator();
            const auto candidate = base / name.str();
            std::error_code error;
            if (std::filesystem::create_directory(candidate, error)) {
                path_ = candidate;
                return;
            }
        }
        throw std::runtime_error(
            "unable to create an owned temporary directory");
    }

    OwnedTemporaryDirectory(const OwnedTemporaryDirectory&) = delete;
    OwnedTemporaryDirectory& operator=(const OwnedTemporaryDirectory&) =
        delete;

    ~OwnedTemporaryDirectory() {
        std::error_code error;
        std::filesystem::permissions(path_, std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::add,
                                     error);
        std::filesystem::remove_all(path_, error);
    }

    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

nnue::NetworkParameters fixture_parameters() {
    nnue::NetworkParameters parameters;
    parameters.accumulator_size = 4;
    parameters.hidden_size = 2;
    parameters.output_scale = 100.0F;
    parameters.white_bias.assign(parameters.accumulator_size, 0.0F);
    parameters.black_bias.assign(parameters.accumulator_size, 0.0F);
    const auto transformer_size =
        parameters.feature_count * parameters.accumulator_size;
    parameters.white_transformer.assign(transformer_size, 0.0F);
    parameters.black_transformer.assign(transformer_size, 0.0F);
    parameters.linear1.assign(
        parameters.hidden_size * parameters.accumulator_size * 2U, 0.0F);
    parameters.linear1_bias = {0.25F, 0.5F};
    parameters.linear2 = {1.0F, 0.0F, 0.0F, 1.0F};
    parameters.linear2_bias = {0.0F, 0.0F};
    parameters.output = {1.0F, 2.0F};
    parameters.output_bias = 0.0F;
    return parameters;
}

chess::Position position_from_fen(std::string_view fen) {
    auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(std::move(parsed));
}

std::vector<char> read_bytes(const std::filesystem::path& path) {
    std::ifstream source(path, std::ios::binary);
    require(static_cast<bool>(source),
            "unable to read '" + path.string() + "'");
    return {std::istreambuf_iterator<char>(source),
            std::istreambuf_iterator<char>()};
}

void write_bytes(const std::filesystem::path& path,
                 const std::vector<char>& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    require(static_cast<bool>(output),
            "unable to write '" + path.string() + "'");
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

std::string number(double value) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(9) << value;
    return output.str();
}

void emit(std::string_view record_type, std::string_view key,
          std::string_view value, std::string_view unit,
          std::string_view status, std::string_view details = {}) {
    std::cout << record_type << '\t' << key << '\t' << value << '\t' << unit
              << '\t' << status << '\t' << details << '\n';
}

// The corrupted copy is created in an owned temporary directory; the
// candidate path and its directory are read-only inputs. `inspect` receives
// the corrupt path after it is written and is used by regression tests.
void check_uci_loads_and_rejects_corruption(
    const std::filesystem::path& network_path,
    const std::function<void(const std::filesystem::path&)>& inspect = {}) {
    OwnedTemporaryDirectory owned;
    uci::UciController controller;
    std::ostringstream protocol;
    std::ostringstream diagnostics;
    std::istringstream valid_input(
        "setoption name NNUEFile value " + network_path.string() + "\nquit\n");
    require(controller.run(valid_input, protocol, diagnostics) == 0,
            "UCI controller failed while loading the candidate");
    require(controller.options().nnue_file == network_path.string(),
            "UCI controller did not activate the candidate");
    require(diagnostics.str().empty(),
            "UCI controller reported diagnostics for the candidate: " +
                diagnostics.str());

    const auto corrupt_path =
        owned.path() / (network_path.filename().string() + ".corrupt");
    auto bytes = read_bytes(network_path);
    require(bytes.size() > nnue::kWeightFileHeaderSize,
            "candidate network is smaller than its header");
    bytes.back() = static_cast<char>(bytes.back() ^ 1);
    write_bytes(corrupt_path, bytes);
    if (inspect) {
        inspect(corrupt_path);
    }

    std::ostringstream bad_diagnostics;
    std::istringstream corrupt_input(
        "setoption name NNUEFile value " + network_path.string() + "\n"
        "setoption name NNUEFile value " + corrupt_path.string() + "\nquit\n");
    require(controller.run(corrupt_input, protocol, bad_diagnostics) == 0,
            "UCI controller failed while rejecting the corrupt payload");
    require(controller.options().nnue_file == network_path.string(),
            "corrupt payload replaced the active candidate");
    require(bad_diagnostics.str().find("checksum failure") != std::string::npos,
            "corrupt payload was not rejected with a checksum failure");
}

struct ParitySummary {
    std::size_t case_count = 0;
    std::size_t float_failures = 0;
    std::size_t integer_failures = 0;
    double max_float_drift = 0.0;
    double max_integer_drift = 0.0;
};

// Evaluates every case, emitting one record per case, and returns the
// aggregate drift. Malformed input is an error rather than a mismatch.
ParitySummary run_parity_cases(const std::filesystem::path& cases_path,
                               const nnue::NnueNetwork& network,
                               double float_tolerance,
                               double integer_tolerance) {
    std::ifstream input(cases_path);
    require(static_cast<bool>(input),
            "unable to open parity cases '" + cases_path.string() + "'");

    ParitySummary summary;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty() || line.front() == '#') {
            continue;
        }
        const auto separator = line.find('\t');
        require(separator != std::string::npos,
                "parity case " + std::to_string(line_number) +
                    " is missing its tab separator");
        std::size_t parsed_characters = 0;
        double expected = 0.0;
        try {
            expected = std::stod(line.substr(0, separator), &parsed_characters);
        } catch (const std::exception&) {
            parsed_characters = 0;
        }
        require(parsed_characters == separator && std::isfinite(expected),
                "parity case " + std::to_string(line_number) +
                    " has an invalid expected score");
        const auto parsed = chess::parse_fen(line.substr(separator + 1U));
        require(std::holds_alternative<chess::Position>(parsed),
                "parity case " + std::to_string(line_number) +
                    " has an invalid FEN");
        const auto& position = std::get<chess::Position>(parsed);
        const auto float_actual =
            static_cast<double>(network.evaluate_float(position));
        const auto integer_actual =
            static_cast<double>(network.evaluate(position));
        const auto float_drift = std::abs(float_actual - expected);
        const auto integer_drift = std::abs(integer_actual - expected);
        const bool float_ok = float_drift <= float_tolerance;
        const bool integer_ok = integer_drift <= integer_tolerance;
        ++summary.case_count;
        summary.float_failures += float_ok ? 0U : 1U;
        summary.integer_failures += integer_ok ? 0U : 1U;
        summary.max_float_drift = std::max(summary.max_float_drift, float_drift);
        summary.max_integer_drift =
            std::max(summary.max_integer_drift, integer_drift);
        emit("case", std::to_string(summary.case_count), number(float_actual),
             "runtime_units", float_ok && integer_ok ? "pass" : "fail",
             "line=" + std::to_string(line_number) +
                 ";expected=" + number(expected) +
                 ";integer=" + number(integer_actual) +
                 ";float_drift=" + number(float_drift) +
                 ";integer_drift=" + number(integer_drift));
    }
    require(summary.case_count != 0U, "parity cases file is empty");
    return summary;
}

int run_reported_parity(const std::filesystem::path& network_path,
                        const std::filesystem::path& cases_path,
                        double float_tolerance, double integer_tolerance) {
    require(std::isfinite(float_tolerance) && float_tolerance >= 0.0 &&
                std::isfinite(integer_tolerance) && integer_tolerance >= 0.0,
            "parity tolerances must be finite and non-negative");
    std::cout << "record_type\tkey\tvalue\tunit\tstatus\tdetails\n";
    emit("metadata", "helper", kHelperName, "id", "pass");
    emit("metadata", "build_type", chess::build_info::type, "build", "pass");
    emit("metadata", "build_identity", chess::build_info::identity, "sha256",
         "pass");
    emit("metadata", "compiler", compiler(), "compiler", "pass");
    emit("metadata", "runtime_sources", chess::parity_build_info::runtime_sources,
         "path:sha256;", "pass");
    emit("metadata", "helper_source_sha256",
         chess::parity_build_info::export_integration_source_sha256, "sha256",
         "pass");
    emit("metadata", "network_path", network_path.string(), "path", "pass");
    emit("metadata", "output_buckets",
         std::to_string(nnue::WeightFile::inspect(network_path).output_buckets),
         "buckets", "pass");
    emit("metadata", "float_tolerance", number(float_tolerance),
         "runtime_units", "pass");
    emit("metadata", "integer_tolerance", number(integer_tolerance),
         "runtime_units", "pass");

    const auto parameters = nnue::WeightFile::load(network_path);
    const auto network = nnue::NnueNetwork::from_parameters(parameters);
    check_uci_loads_and_rejects_corruption(network_path);
    emit("acceptance", "corrupt_payload_rejected", "1", "bool", "pass",
         "corrupt copy written to an owned temporary directory");

    const auto summary = run_parity_cases(cases_path, network, float_tolerance,
                                          integer_tolerance);
    const bool float_ok = summary.float_failures == 0U;
    const bool integer_ok = summary.integer_failures == 0U;
    emit("measurement", "case_count", std::to_string(summary.case_count),
         "cases", "pass");
    emit("measurement", "float_failure_count",
         std::to_string(summary.float_failures), "cases",
         float_ok ? "pass" : "fail");
    emit("measurement", "integer_failure_count",
         std::to_string(summary.integer_failures), "cases",
         integer_ok ? "pass" : "fail");
    emit("measurement", "max_float_drift", number(summary.max_float_drift),
         "runtime_units", float_ok ? "pass" : "fail");
    emit("measurement", "max_integer_drift", number(summary.max_integer_drift),
         "runtime_units", integer_ok ? "pass" : "fail");
    emit("acceptance", "candidate_float_parity", float_ok ? "1" : "0", "bool",
         float_ok ? "pass" : "fail");
    emit("acceptance", "candidate_integer_parity", integer_ok ? "1" : "0",
         "bool", integer_ok ? "pass" : "fail");
    return float_ok && integer_ok ? 0 : 1;
}

void assert_owned_corruption_fixture_behaviour() {
    OwnedTemporaryDirectory candidate_directory;
    const auto network_path = candidate_directory.path() / "candidate.nnue";
    nnue::WeightFile::save(network_path, fixture_parameters(),
                           nnue::QuantizationScales{0.25F, 0.25F});
    const auto sentinel_path = std::filesystem::path(network_path.string() +
                                                     ".corrupt");
    const std::vector<char> sentinel{'s', 'e', 'n', 't', 'i', 'n', 'e', 'l',
                                     '\n'};
    write_bytes(sentinel_path, sentinel);
    const auto network_bytes = read_bytes(network_path);

    // The candidate directory is read-only for the whole check.
    std::filesystem::permissions(
        candidate_directory.path(),
        std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
        std::filesystem::perm_options::replace);
    std::filesystem::path success_directory;
    check_uci_loads_and_rejects_corruption(
        network_path, [&](const std::filesystem::path& corrupt) {
            success_directory = corrupt.parent_path();
            assert(corrupt.parent_path() != candidate_directory.path());
            assert(std::filesystem::is_regular_file(corrupt));
        });
    assert(!success_directory.empty());
    assert(!std::filesystem::exists(success_directory));

    std::filesystem::path failure_directory;
    bool failed = false;
    try {
        check_uci_loads_and_rejects_corruption(
            network_path, [&](const std::filesystem::path& corrupt) {
                failure_directory = corrupt.parent_path();
                throw std::runtime_error("injected failure");
            });
    } catch (const std::runtime_error& error) {
        failed = std::string_view(error.what()) == "injected failure";
    }
    assert(failed);
    assert(!failure_directory.empty());
    assert(!std::filesystem::exists(failure_directory));

    std::filesystem::permissions(candidate_directory.path(),
                                 std::filesystem::perms::owner_all,
                                 std::filesystem::perm_options::add);
    assert(read_bytes(sentinel_path) == sentinel);
    assert(read_bytes(network_path) == network_bytes);
    std::size_t entries = 0;
    for ([[maybe_unused]] const auto& entry :
         std::filesystem::directory_iterator(candidate_directory.path())) {
        ++entries;
    }
    assert(entries == 2U);
}

void self_test() {
    assert(!chess::parity_build_info::runtime_sources.empty());
    assert(chess::parity_build_info::export_integration_source_sha256.size() ==
           64U);
    assert_owned_corruption_fixture_behaviour();

    OwnedTemporaryDirectory directory;
    const auto path = directory.path() / "fixture.nnue";
    nnue::WeightFile::save(path, fixture_parameters(),
                           nnue::QuantizationScales{0.25F, 0.25F});
    const auto network = nnue::WeightFile::load_network(path);
    assert(network.evaluate(chess::Position::startpos()) == 125);
    check_uci_loads_and_rejects_corruption(path);
}

void check_metadata(const std::filesystem::path& path) {
    const auto metadata = nnue::WeightFile::inspect(path);
    const bool v1 = metadata.version == nnue::kWeightFileVersion &&
                    metadata.output_buckets == 1U;
    const bool v2 = metadata.version == nnue::kWeightFileBucketedVersion &&
                    metadata.output_buckets >= 2U &&
                    metadata.output_buckets <= nnue::kMaxOutputBuckets;
    require((v1 || v2) &&
                metadata.header_size == nnue::kWeightFileHeaderSize &&
                metadata.feature_layout_id == nnue::kHalfKpFeatureLayoutId &&
                metadata.feature_count == nnue::kFeatureCount &&
                metadata.accumulator_size > 0U && metadata.hidden_size > 0U &&
                metadata.transformer_bits == 16U &&
                metadata.dense_bits == 16U &&
                metadata.scales.transformer > 0.0F &&
                metadata.scales.dense > 0.0F && metadata.payload_size > 0U &&
                metadata.output_scale > 0.0F,
            "candidate network metadata is not a supported v1 or v2 payload");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 1 && argc != 2 && argc != 4 && argc != 5) {
        std::cerr << "usage: nnue_export_integration_test [network [cases "
                     "float_tolerance [integer_tolerance]]]\n";
        return 2;
    }
    try {
        if (argc == 1) {
            self_test();
            return 0;
        }
        const std::filesystem::path path(argv[1]);
        check_metadata(path);
        if (argc == 4 || argc == 5) {
            const auto float_tolerance = std::stod(argv[3]);
            const auto integer_tolerance =
                argc == 5 ? std::stod(argv[4]) : float_tolerance;
            return run_reported_parity(path, argv[2], float_tolerance,
                                       integer_tolerance);
        }
        const auto network = nnue::WeightFile::load_network(path);
        check_uci_loads_and_rejects_corruption(path);
        require(network.evaluate(position_from_fen(
                    "8/8/8/8/8/8/1p6/K1k5 w - - 0 1")) == 190,
                "white-to-move fixture score mismatch");
        require(network.evaluate(position_from_fen(
                    "8/8/8/8/8/8/1p6/K1k5 b - - 0 1")) == 70,
                "black-to-move fixture score mismatch");
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        return 1;
    }
    return 0;
}
