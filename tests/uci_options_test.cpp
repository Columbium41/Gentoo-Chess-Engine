#include <cassert>
#include <chrono>
#include <sstream>
#include <string>

#include "uci/uci.hpp"

int main() {
    using namespace std::chrono_literals;
    // budget is the hard limit; soft is zero when no soft limit is expected.
    struct Case {
        const char* command; chess::Color side;
        std::chrono::milliseconds budget; std::chrono::milliseconds soft;
    };
    const Case cases[] = {
        {"go wtime 3000 btime 9000", chess::Color::White, 472ms, 118ms},
        {"go wtime 3000 btime 9000", chess::Color::Black, 1432ms, 358ms},
        {"go wtime 3000 winc 40 binc 900 movestogo 10", chess::Color::White, 1308ms, 327ms},
        {"go btime 3000 binc 50 winc 900 movestogo 10", chess::Color::Black, 1336ms, 334ms},
        {"go wtime 10 winc 1000", chess::Color::White, 1ms, 1ms},
        {"go wtime 0", chess::Color::White, 1ms, 1ms},
        {"go wtime 1 movestogo 100", chess::Color::White, 1ms, 1ms},
        {"go movetime 27 wtime 1", chess::Color::White, 27ms, 0ms},
        {"go movetime 500", chess::Color::White, 500ms, 0ms},
        {"go infinite wtime 3000", chess::Color::White, 472ms, 118ms},
        // movestogo 1 may spend most of the remaining clock.
        {"go wtime 1030 movestogo 1", chess::Color::White, 900ms, 900ms},
    };
    for (const auto& test : cases) {
        search::SearchLimits limits;
        std::string error;
        assert(uci::parse_go(test.command, test.side, limits, error));
        assert(limits.move_time == test.budget);
        if (test.soft == 0ms) {
            assert(!limits.soft_time);
        } else {
            assert(limits.soft_time == test.soft);
        }
    }
    // Invariant over many clocks: 1 <= soft <= hard <= clock (or 1 ms).
    for (const long long clock : {1LL, 5LL, 29LL, 30LL, 31LL, 100LL, 8000LL, 600000LL}) {
        for (const long long inc : {0LL, 80LL, 5000LL}) {
            for (const int mtg : {0, 1, 2, 40, 500}) {
                std::string command = "go wtime " + std::to_string(clock) +
                                      " winc " + std::to_string(inc);
                if (mtg > 0) command += " movestogo " + std::to_string(mtg);
                search::SearchLimits limits;
                std::string error;
                assert(uci::parse_go(command, chess::Color::White, limits, error));
                assert(limits.soft_time && limits.move_time);
                assert(*limits.soft_time >= 1ms);
                assert(*limits.soft_time <= *limits.move_time);
                assert(*limits.move_time <= std::chrono::milliseconds(clock));
            }
        }
    }
    {
        // Tiny clock never yields zero and never exceeds the clock.
        search::SearchLimits limits;
        std::string error;
        assert(uci::parse_go("go wtime 5", chess::Color::White, limits, error));
        assert(limits.move_time == 1ms);
    }
    for (const auto* command : {"go winc 50", "go btime 20", "go movestogo 4"}) {
        search::SearchLimits limits;
        std::string error;
        assert(!uci::parse_go(command, chess::Color::White, limits, error));
    }
    uci::UciController controller;
    std::ostringstream protocol, diagnostics;
    std::istringstream input(
        "setoption name Hash value 48\n"
        "setoption name Threads value 1\n"
        "setoption name NNUEFile value a network.nnue\n"
        "setoption name OwnBook value true\n"
        "setoption name Hash value 0\n"
        "setoption name Threads value 4\n"
        "setoption name Threads value 0\n"
        "setoption name Threads value 65\n"
        "setoption name OwnBook value invalid\n"
        "setoption name NNUEFile\n"
        "setoption name NNUEFile network.nnue\n"
        "setoption name Unknown value network.nnue\nquit\n");
    controller.run(input, protocol, diagnostics);
    assert(controller.options().hash == 48);
    assert(controller.options().threads == 4);
    assert(controller.options().nnue_file.empty());
    assert(controller.options().own_book);
    assert(protocol.str().empty());
    assert(!diagnostics.str().empty());
    const auto errors_before_clear = diagnostics.str();
    std::istringstream clear("setoption name NNUEFile value\nquit\n");
    controller.run(clear, protocol, diagnostics);
    assert(controller.options().nnue_file.empty());
    assert(diagnostics.str() == errors_before_clear);

    search::SearchLimits whitespace_limits;
    std::string whitespace_error;
    assert(uci::parse_go("go\tdepth\t1\r", chess::Color::White,
                         whitespace_limits, whitespace_error));
    assert(whitespace_limits.depth == 1);

    uci::UciController whitespace_controller;
    std::ostringstream whitespace_protocol, whitespace_diagnostics;
    std::istringstream whitespace_input(
        "uci\r\n"
        "isready\r\n"
        "go\tnodes\t1\r\n"
        "quit\r\n");
    whitespace_controller.run(whitespace_input, whitespace_protocol,
                              whitespace_diagnostics);
    assert(whitespace_diagnostics.str().empty());
    assert(whitespace_protocol.str().find("uciok\n") != std::string::npos);
    assert(whitespace_protocol.str().find("readyok\n") != std::string::npos);
    assert(whitespace_protocol.str().find("bestmove ") != std::string::npos);

    std::string long_position = "position startpos moves";
    for (int cycle = 0; cycle < 128; ++cycle) {
        long_position += " g1f3 g8f6 f3g1 f6g8";
    }
    long_position += "\r\ngo nodes 1\r\nquit\r\n";
    uci::UciController long_history_controller;
    std::ostringstream long_history_protocol, long_history_diagnostics;
    std::istringstream long_history_input(long_position);
    long_history_controller.run(long_history_input, long_history_protocol,
                                long_history_diagnostics);
    assert(long_history_diagnostics.str().empty());
    assert(long_history_protocol.str().find("bestmove ") != std::string::npos);
}
