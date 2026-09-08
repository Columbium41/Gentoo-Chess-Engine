#include <iostream>

#include "uci/uci.hpp"

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    return uci::UciController{}.run(std::cin, std::cout, std::cerr);
}
