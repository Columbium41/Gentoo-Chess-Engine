#pragma once

#include "search/search.hpp"

namespace search::nnue_test_access {

struct SearchStorageAccess {
    static void set_nnue_rebuild_reference(SearchStorage& storage,
                                            bool enabled) noexcept {
        storage.nnue_rebuild_reference_ = enabled;
    }
};

}  // namespace search::nnue_test_access
