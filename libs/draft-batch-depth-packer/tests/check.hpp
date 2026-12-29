#pragma once

#include "draft_batch/packer.hpp"

#include <cstdio>
#include <cstdlib>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expression);
    std::abort();
}

struct Random {
    std::uint32_t state;

    std::uint32_t next() noexcept {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

inline bool same_verdict(const draft_batch::Verdict& a, const draft_batch::Verdict& b) {
    return a.seq_id == b.seq_id && a.next_pos == b.next_pos &&
           a.committed_count == b.committed_count && a.kv_rollback_len == b.kv_rollback_len &&
           a.committed_tokens == b.committed_tokens;
}

} // namespace test

#define CHECK(expr) do { if (!(expr)) ::test::fail(#expr, __FILE__, __LINE__); } while (false)
