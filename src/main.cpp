#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include "chess/build_info.hpp"
#include "uci/uci.hpp"

namespace {

// The running executable with symlinks resolved; empty when unknown.
std::filesystem::path executable_path() {
    std::filesystem::path path;
#if defined(__APPLE__)
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string buffer(size, '\0');
    if (_NSGetExecutablePath(buffer.data(), &size) == 0) {
        path = buffer.c_str();
    }
#elif defined(_WIN32)
    std::wstring buffer(32768, L'\0');
    const DWORD size = GetModuleFileNameW(nullptr, buffer.data(),
                                          static_cast<DWORD>(buffer.size()));
    if (size > 0 && size < buffer.size()) {
        buffer.resize(size);
        path = buffer;
    }
#elif defined(__linux__)
    path = "/proc/self/exe";
#endif
    std::error_code error;
    path = std::filesystem::canonical(path, error);
    return error ? std::filesystem::path{} : path;
}

// A copy of the default network next to the executable, as in release
// packages, takes precedence over the path configured at build time.
std::filesystem::path default_network() {
    const std::filesystem::path configured{chess::build_info::default_nnue_file};
    const auto executable = executable_path();
    if (configured.empty() || executable.empty()) {
        return configured;
    }
    const auto bundled = executable.parent_path() / configured.filename();
    std::error_code error;
    return std::filesystem::is_regular_file(bundled, error) ? bundled : configured;
}

}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    return uci::UciController{default_network()}
        .run(std::cin, std::cout, std::cerr);
}
