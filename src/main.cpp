#include <filesystem>
#include <iostream>

#include "chess/build_info.hpp"
#include "uci/uci.hpp"

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    return uci::UciController{std::filesystem::path{
               chess::build_info::default_nnue_file}}
        .run(std::cin, std::cout, std::cerr);
}
