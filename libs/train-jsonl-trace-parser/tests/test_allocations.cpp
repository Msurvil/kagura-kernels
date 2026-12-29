#include "check.hpp"
#include "train_jsonl/trace.hpp"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t bytes, std::align_val_t alignment) {
    const auto a = static_cast<std::size_t>(alignment);
    if (bytes > std::numeric_limits<std::size_t>::max() - a - sizeof(void*)) throw std::bad_alloc();
    std::size_t space = bytes + a;
    void* base = allocate(space + sizeof(void*));
    void* p = static_cast<char*>(base) + sizeof(void*);
    std::align(a, bytes, p, space);
    std::memcpy(static_cast<char*>(p) - sizeof(base), &base, sizeof(base));
    return p;
}

void aligned_free(void* p) noexcept {
    if (!p) return;
    void* base;
    std::memcpy(&base, static_cast<char*>(p) - sizeof(base), sizeof(base));
    std::free(base);
}
} // namespace

void* operator new(std::size_t bytes) { return allocate(bytes); }
void* operator new[](std::size_t bytes) { return allocate(bytes); }
void* operator new(std::size_t bytes, std::align_val_t a) { return aligned_allocate(bytes, a); }
void* operator new[](std::size_t bytes, std::align_val_t a) { return aligned_allocate(bytes, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }

int main() {
    using namespace train_jsonl;
    const std::string_view row = R"({"session_id":"long\u002didentifier-for-the-allocation-test","role":"assistant","content":[{"type":"thinking","thinking":"first"},{"type":"tool_use","id":"x","name":"run","input":{"cmd":"make"}}],"usage":{"input_tokens":5,"output_tokens":2}})";
    std::string input;
    for (int i = 0; i < 100; ++i) {
        input += row;
        input += "\n{\"type\":\"tool_result\",\"output\":\"finished\"}\n{}!\n";
    }
    JsonParser json;
    json.reserve(64, 16);
    TraceParser parser;
    const auto run = [&]() {
        parser.reset();
        for (std::size_t pos = 0; pos < input.size(); pos += 73)
            parser.feed(std::string_view(input).substr(pos, 73));
        return parser.finish().summary();
    };
    const auto expected = run();
    check(expected == Summary{200, 100, 100, 100, 100, 100, 1700, {500, 200, 700}});
    check(allocations > 0);
    const auto before = allocations;
    for (int i = 0; i < 100; ++i) {
        check(json.parse(row).get("session_id").equals("long-identifier-for-the-allocation-test"));
        check(run() == expected);
    }
    check(allocations == before);
}
