#pragma once

#include "nvme_pipe/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d check failed: %s\n", __FILE__, __LINE__, #expr); \
    std::abort(); \
} } while (false)

namespace test {

using namespace nvme_pipe;

template<class Exception, class F>
void expect_error(F action) {
    try {
        action();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

inline std::vector<std::byte> pattern(std::size_t length) {
    std::vector<std::byte> data(length);
    std::uint32_t value = 82761;
    for (auto& b : data) {
        value = 1664525u * value + 1013904223u;
        b = static_cast<std::byte>(value >> 24);
    }
    return data;
}

struct TempFile {
    std::filesystem::path path;

    explicit TempFile(std::span<const std::byte> bytes) {
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("nvme-pipe-" + std::to_string(nonce) + ".bin");
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.close();
        CHECK(out.good());
    }

    ~TempFile() {
        std::error_code error;
        std::filesystem::remove(path, error);
        CHECK(!error);
    }
};

struct Reassembly {
    std::size_t offset;
    std::vector<std::byte> output;
    std::vector<unsigned char> seen;
    std::vector<std::uint64_t> order;
    RequestId observed = invalid_request;
    std::size_t calls = 0;

    Reassembly(std::size_t start, std::size_t length, std::size_t chunk = default_chunk_size)
        : offset(start), output(length + 2, std::byte{0xe1}),
          seen(static_cast<std::size_t>(SubblockSplitter(start, length, chunk).count())),
          order(seen.size()) {}

    static StageResult copy(void* context, const StageView& view, StageCompletion) {
        auto& self = *static_cast<Reassembly*>(context);
        const auto& b = view.block;
        if (self.calls == 0) {
            self.observed = view.request_id;
        }
        CHECK(self.observed == view.request_id);
        CHECK(b.index < self.seen.size());
        const auto index = static_cast<std::size_t>(b.index);
        CHECK(self.seen[index]++ == 0);
        self.order[self.calls++] = b.index;
        CHECK(b.read_offset + b.slice_offset == self.offset + b.request_offset);
        CHECK(b.request_offset + b.slice_size <= self.output.size() - 2);
        CHECK(view.bytes.size() == b.slice_size);
        CHECK(reinterpret_cast<std::uintptr_t>(view.bytes.data()) % sector_size == b.slice_offset);
        std::memcpy(self.output.data() + 1 + b.request_offset, view.bytes.data(), view.bytes.size());
        return StageResult::complete;
    }

    void verify(RequestId id, RequestResult result, std::span<const std::byte> source) const {
        CHECK(id != invalid_request);
        CHECK(result.status == Status::ok);
        CHECK(result.staged == seen.size() && result.blocks == seen.size());
        CHECK(calls == seen.size());
        CHECK(calls == 0 || observed == id);
        CHECK(output.front() == std::byte{0xe1} && output.back() == std::byte{0xe1});
        const auto expected = source.subspan(offset, output.size() - 2);
        CHECK(std::equal(expected.begin(), expected.end(), output.begin() + 1));
    }
};

inline StageResult discard(void*, const StageView&, StageCompletion) {
    return StageResult::complete;
}

} // namespace test
