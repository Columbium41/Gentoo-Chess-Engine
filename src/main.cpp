#include <iostream>
#include <string>
#include <string_view>

namespace {

bool starts_with(std::string_view value, std::string_view prefix) {
    return value.size() >= prefix.size() && value.substr(0, prefix.size()) == prefix;
}

void print_uci_identification() {
    std::cout << "id name chess-engine\n"
              << "id author chess-engine\n"
              << "option name Hash type spin default 16 min 1 max 1024\n"
              << "option name Threads type spin default 1 min 1 max 1\n"
              << "uciok\n"
              << std::flush;
}

}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    std::string command;
    while (std::getline(std::cin, command)) {
        if (command == "uci") {
            print_uci_identification();
        } else if (command == "isready") {
            std::cout << "readyok\n" << std::flush;
        } else if (command == "quit") {
            break;
        } else if (command == "ucinewgame" || command == "stop" ||
                   starts_with(command, "setoption") ||
                   starts_with(command, "position")) {
            // State management and search will be added in later milestones.
        } else if (starts_with(command, "go")) {
            // Placeholder until legal move generation and search exist.
            std::cout << "bestmove 0000\n" << std::flush;
        }
    }

    return 0;
}
