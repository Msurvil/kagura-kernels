#pragma once

#include "check.hpp"
#include "wsf/flusher.hpp"

#include <array>
#include <memory>
#include <vector>

namespace test {

inline constexpr wsf::PolicyConfig config{100, 200, 300, 4, 3};

struct Pages {
    const std::size_t page = wsf::page_size();
    std::vector<std::byte> storage;
    std::byte* base;

    explicit Pages(std::size_t count) : storage((count + 1) * page) {
        auto space = storage.size();
        void* start = storage.data();
        base = static_cast<std::byte*>(std::align(page, count * page, start, space));
        CHECK(base);
    }

    std::byte* operator[](std::size_t index) const { return base + index * page; }
};

struct Mock {
    struct Call {
        wsf::Operation operation;
        wsf::RegionInfo region;
    };
    std::array<Call, 16> log{};
    std::size_t calls = 0;
    void* fail_at = nullptr;

    static wsf::Result apply(void* context, wsf::Operation op, wsf::RegionInfo info) noexcept {
        auto& mock = *static_cast<Mock*>(context);
        CHECK(mock.calls < mock.log.size());
        mock.log[mock.calls++] = {op, info};
        if (info.base == mock.fail_at) {
            return {wsf::Status::SystemError, 42};
        }
        return {};
    }

    wsf::Backend backend() noexcept { return {this, apply}; }
};

} // namespace test
