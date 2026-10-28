#include "search/search_params.hpp"

#include <cctype>
#include <cstdio>

namespace search::params {

namespace {

bool equal_ignoring_case(std::string_view lhs, std::string_view rhs) noexcept {
    if (lhs.size() != rhs.size()) {
        return false;
    }
    for (std::size_t index = 0; index < lhs.size(); ++index) {
        if (std::tolower(static_cast<unsigned char>(lhs[index])) !=
            std::tolower(static_cast<unsigned char>(rhs[index]))) {
            return false;
        }
    }
    return true;
}

#if CHESS_SEARCH_TUNE
constexpr std::array<int, kCount> default_values() {
    std::array<int, kCount> values{};
    for (std::size_t index = 0; index < kCount; ++index) {
        values[index] = kSpecs[index].value;
    }
    return values;
}

std::array<int, kCount> g_pending = default_values();
#endif

}  // namespace

#if CHESS_SEARCH_TUNE
std::array<int, kCount> g_active = default_values();
#endif

std::size_t find(std::string_view name) noexcept {
    for (std::size_t index = 0; index < kCount; ++index) {
        if (equal_ignoring_case(kSpecs[index].name, name)) {
            return index;
        }
    }
    return kCount;
}

int active(Id id) noexcept {
#if CHESS_SEARCH_TUNE
    return g_active[static_cast<std::size_t>(id)];
#else
    return kSpecs[static_cast<std::size_t>(id)].value;
#endif
}

bool set_pending(std::string_view name, int value) noexcept {
#if CHESS_SEARCH_TUNE
    const auto index = find(name);
    if (index == kCount || value < kSpecs[index].min ||
        value > kSpecs[index].max) {
        return false;
    }
    g_pending[index] = value;
    return true;
#else
    (void)name;
    (void)value;
    return false;
#endif
}

void apply_pending() {
#if CHESS_SEARCH_TUNE
    if (g_pending == g_active) {
        return;
    }
    const bool lmr_changed =
        g_pending[static_cast<std::size_t>(Id::LmrBase)] !=
            g_active[static_cast<std::size_t>(Id::LmrBase)] ||
        g_pending[static_cast<std::size_t>(Id::LmrDivisor)] !=
            g_active[static_cast<std::size_t>(Id::LmrDivisor)];
    g_active = g_pending;
    if (lmr_changed) {
        rebuild_reduction_table();
    }
#endif
}

void reset_defaults() {
#if CHESS_SEARCH_TUNE
    g_pending = default_values();
    apply_pending();
#endif
}

std::string to_json() {
    std::string out = "{\"tunable\":";
    out += kTunable ? "true" : "false";
    out += ",\"params\":[";
    for (std::size_t index = 0; index < kCount; ++index) {
        const auto& spec = kSpecs[index];
        char numbers[160];
        std::snprintf(numbers, sizeof numbers,
                      "\",\"value\":%d,\"min\":%d,\"max\":%d,"
                      "\"c_end\":%.17g,\"r_end\":%.17g}",
                      active(static_cast<Id>(index)), spec.min, spec.max,
                      spec.c_end, spec.r_end);
        out += index == 0 ? "{\"name\":\"" : ",{\"name\":\"";
        out += spec.name;
        out += numbers;
    }
    out += "]}";
    return out;
}

}  // namespace search::params
