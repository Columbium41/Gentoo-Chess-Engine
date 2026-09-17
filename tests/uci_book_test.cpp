#include <cassert>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <istream>
#include <mutex>
#include <ostream>
#include <streambuf>
#include <string>
#include <thread>
#include <vector>

#include "uci/uci.hpp"

namespace {

using namespace std::chrono_literals;

class CommandBuffer final : public std::streambuf {
public:
    void send(std::string command) {
        std::lock_guard lock(mutex_);
        commands_.push_back(std::move(command));
        ready_.notify_one();
    }

    void close() {
        std::lock_guard lock(mutex_);
        closed_ = true;
        ready_.notify_one();
    }

private:
    int_type underflow() override {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [&] { return closed_ || !commands_.empty(); });
        if (commands_.empty()) {
            return traits_type::eof();
        }
        current_ = std::move(commands_.front());
        commands_.pop_front();
        setg(current_.data(), current_.data(), current_.data() + current_.size());
        return traits_type::to_int_type(*gptr());
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::string> commands_;
    std::string current_;
    bool closed_ = false;
};

class CapturingBuffer final : public std::streambuf {
public:
    std::string next_line() {
        std::unique_lock lock(mutex_);
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (true) {
            const auto newline = contents_.find('\n', consumed_);
            if (newline != std::string::npos) {
                const auto line = contents_.substr(consumed_, newline - consumed_);
                consumed_ = newline + 1;
                return line;
            }
            assert(ready_.wait_until(lock, deadline) != std::cv_status::timeout);
        }
    }

    std::string contents() const {
        std::lock_guard lock(mutex_);
        return contents_;
    }

private:
    std::streamsize xsputn(const char* text, std::streamsize count) override {
        append(text, static_cast<std::size_t>(count));
        return count;
    }

    int_type overflow(int_type character) override {
        if (character != traits_type::eof()) {
            const auto value = traits_type::to_char_type(character);
            append(&value, 1U);
        }
        return character;
    }

    void append(const char* text, std::size_t count) {
        std::lock_guard lock(mutex_);
        contents_.append(text, count);
        ready_.notify_all();
    }

    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::string contents_;
    std::size_t consumed_ = 0;
};

std::filesystem::path temporary_book_path(const char* name) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() /
           (std::string("chess-engine-uci-") + name + "-" +
            std::to_string(stamp) + ".book");
}

void write_file(const std::filesystem::path& path, const char* contents) {
    std::ofstream output(path);
    assert(output);
    output << contents;
    assert(output);
}

class UciSession final {
public:
    UciSession()
        : input_(&commands_), protocol_(&protocol_buffer_),
          diagnostics_(&diagnostics_buffer_), worker_([&] {
              assert(controller_.run(input_, protocol_, diagnostics_) == 0);
          }) {}

    ~UciSession() {
        if (worker_.joinable()) {
            commands_.close();
            worker_.join();
        }
    }

    void send(const char* command) { commands_.send(std::string(command) + '\n'); }
    std::string next_protocol_line() { return protocol_buffer_.next_line(); }
    std::string diagnostics() const { return diagnostics_buffer_.contents(); }
    const uci::Options& options() const { return controller_.options(); }

    void quit() {
        send("quit");
        worker_.join();
    }

private:
    CommandBuffer commands_;
    CapturingBuffer protocol_buffer_;
    CapturingBuffer diagnostics_buffer_;
    std::istream input_;
    std::ostream protocol_;
    std::ostream diagnostics_;
    uci::UciController controller_;
    std::thread worker_;
};

std::vector<std::string> wait_for_bestmove(UciSession& session) {
    std::vector<std::string> lines;
    do {
        lines.push_back(session.next_protocol_line());
    } while (!lines.back().starts_with("bestmove "));
    return lines;
}

std::vector<std::string> go_and_wait(UciSession& session, const char* command) {
    session.send(command);
    return wait_for_bestmove(session);
}

void assert_search_fallback(const std::vector<std::string>& lines) {
    assert(lines.back().starts_with("bestmove "));
    assert(lines.back() != "bestmove 0000");
}

}  // namespace

int main() {
    const auto valid_path = temporary_book_path("valid");
    const auto malformed_path = temporary_book_path("malformed");
    const auto illegal_path = temporary_book_path("illegal");
    write_file(valid_path,
               "# chess-engine-book-v1\n"
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -; e2e4; 100\n");
    write_file(malformed_path,
               "# chess-engine-book-v1\n"
               "not a book record\n");
    write_file(illegal_path,
               "# chess-engine-book-v1\n"
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -; e2e5; 100\n");

    UciSession session;
    session.send("uci");
    for (int line = 0; line < 8; ++line) {
        session.next_protocol_line();
    }

    // Changing a book option interrupts and joins an active root search.
    session.send("position startpos");
    session.send("go infinite");
    session.send((std::string("setoption name BookFile value ") + valid_path.string()).c_str());
    assert_search_fallback(wait_for_bestmove(session));
    session.send("setoption name OwnBook value true");

    const auto book_hit = go_and_wait(session, "go depth 5");
    assert(book_hit.size() == 1U);
    assert(book_hit.front() == "bestmove e2e4");
    assert(session.options().book_file == valid_path.string());
    assert(session.options().own_book);

    session.send("setoption name OwnBook value invalid");
    const auto retained_after_bad_boolean = go_and_wait(session, "go depth 5");
    assert(retained_after_bad_boolean.size() == 1U);
    assert(retained_after_bad_boolean.front() == "bestmove e2e4");

    session.send((std::string("setoption name BookFile value ") +
                  (valid_path.string() + ".missing")).c_str());
    const auto retained_after_missing = go_and_wait(session, "go depth 5");
    assert(retained_after_missing.size() == 1U);
    assert(retained_after_missing.front() == "bestmove e2e4");
    assert(session.options().book_file == valid_path.string());

    session.send((std::string("setoption name BookFile value ") + malformed_path.string()).c_str());
    const auto retained_after_malformed = go_and_wait(session, "go depth 5");
    assert(retained_after_malformed.size() == 1U);
    assert(retained_after_malformed.front() == "bestmove e2e4");
    assert(session.options().book_file == valid_path.string());

    session.send("setoption name OwnBook value false");
    const auto book_disabled = go_and_wait(session, "go depth 1");
    assert_search_fallback(book_disabled);
    assert(book_disabled.size() >= 2U);
    assert(book_disabled.front().starts_with("info depth "));

    session.send("setoption name OwnBook value true");
    session.send((std::string("setoption name BookFile value ") + illegal_path.string()).c_str());
    assert_search_fallback(go_and_wait(session, "go depth 1"));

    session.send((std::string("setoption name BookFile value ") + valid_path.string()).c_str());
    session.send("position startpos moves e2e4");
    assert_search_fallback(go_and_wait(session, "go depth 1"));

    session.send("setoption name BookFile value");
    session.send("position startpos");
    assert_search_fallback(go_and_wait(session, "go depth 1"));

    session.send("position fen 7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    const auto terminal = go_and_wait(session, "go depth 1");
    assert(terminal.size() == 1U);
    assert(terminal.front() == "bestmove 0000");

    session.quit();
    assert(session.options().own_book);
    assert(session.options().book_file.empty());
    const auto diagnostics = session.diagnostics();
    assert(diagnostics.find("invalid option: value is not a boolean") != std::string::npos);
    assert(diagnostics.find("invalid option: unable to open opening book") != std::string::npos);
    assert(diagnostics.find("invalid option: invalid opening book record on line 2") != std::string::npos);

    std::filesystem::remove(valid_path);
    std::filesystem::remove(malformed_path);
    std::filesystem::remove(illegal_path);
}
