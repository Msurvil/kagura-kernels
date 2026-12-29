#pragma once

#include <wddm_vram/guard.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <dxgi1_4.h>

namespace wddm_vram {

// The caller owns the adapter and chooses the node corresponding to the allocator.
[[nodiscard]] inline std::optional<Budget> query_local_budget(
    IDXGIAdapter3& adapter, UINT node = 0, std::uint64_t tracked_usage_bytes = 0) noexcept {
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (FAILED(adapter.QueryVideoMemoryInfo(node, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
        return std::nullopt;
    }
    return Budget{info.Budget, info.CurrentUsage, tracked_usage_bytes};
}

} // namespace wddm_vram
#endif
