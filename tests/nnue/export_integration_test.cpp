#include <cassert>
#include <chrono>
#include <filesystem>

#include "chess/position.hpp"
#include "nnue/nnue.hpp"
#include "nnue/weight_file.hpp"

namespace {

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

std::filesystem::path temporary_path() {
    return std::filesystem::temp_directory_path() /
           ("chess-engine-export-integration-" +
            std::to_string(std::chrono::steady_clock::now()
                               .time_since_epoch()
                               .count()) +
            ".nnue");
}

}  // namespace

int main(int argc, char** argv) {
    const auto path = argc > 1 ? std::filesystem::path(argv[1])
                               : temporary_path();
    if (argc == 1) {
        nnue::WeightFile::save(path, fixture_parameters(),
                               nnue::QuantizationScales{0.25F, 0.25F});
    }

    const auto metadata = nnue::WeightFile::inspect(path);
    assert(metadata.version == nnue::kWeightFileVersion);
    assert(metadata.header_size == nnue::kWeightFileHeaderSize);
    assert(metadata.feature_layout_id == nnue::kHalfKpFeatureLayoutId);
    assert(metadata.feature_count == nnue::kFeatureCount);
    assert(metadata.accumulator_size > 0U);
    assert(metadata.hidden_size > 0U);
    assert(metadata.transformer_bits == 16U);
    assert(metadata.dense_bits == 16U);
    assert(metadata.scales.transformer > 0.0F);
    assert(metadata.scales.dense > 0.0F);
    assert(metadata.payload_size > 0U);
    assert(metadata.output_scale > 0.0F);

    const auto parameters = nnue::WeightFile::load(path);
    assert(parameters.output_scale == metadata.output_scale);
    const auto network = nnue::NnueNetwork::from_parameters(parameters);
    const auto score = network.evaluate(chess::Position::startpos());
    assert(score >= -30000 && score <= 30000);
    if (argc == 1) {
        assert(score == 125);
        std::filesystem::remove(path);
    }
}
