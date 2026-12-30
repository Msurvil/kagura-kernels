#include "support.hpp"

#include <limits>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
bool counting = false;
std::size_t allocations = 0;

void* allocate_bytes(std::size_t size, std::size_t alignment = 0) {
    if (counting) ++allocations;
    if (!size) size = 1;
    void* ptr = nullptr;
    if (!alignment) {
        ptr = std::malloc(size);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(size, alignment);
#else
        if (size > std::numeric_limits<std::size_t>::max() - (alignment - 1)) throw std::bad_alloc{};
        ptr = std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment);
#endif
    }
    if (!ptr) throw std::bad_alloc{};
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate_bytes(n); }
void* operator new[](std::size_t n) { return allocate_bytes(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_bytes(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_bytes(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    static_assert(sizeof(toolcall::Parser) <= 1024);
    constexpr std::size_t chunks = 8192;
    const std::string block(4096, 'x');
    std::size_t bytes = 0;
    unsigned calls = 0;
    unsigned warnings = 0;
    const auto sink = [&](const toolcall::Event& event) {
        if (const auto* part = std::get_if<toolcall::ToolArgDelta>(&event))
            bytes += part->json_fragment.size();
        if (const auto* end = std::get_if<toolcall::ToolCallEnd>(&event))
            calls += end->complete ? 1u : 0u;
        if (std::holds_alternative<toolcall::ParseRecoveryWarning>(event)) ++warnings;
    };

    counting = true;
    toolcall::Parser parser(sink);
    parser.feed(R"(hello<think>plan</think><tool_call>{"name":"read","arguments":{"s":")");
    const auto header = bytes;
    bool live = true;
    for (std::size_t i = 0; i < chunks; ++i) {
        parser.feed(block);
        live = live && bytes == header + (i + 1) * block.size() && !parser.pending_prefix_bytes();
    }
    parser.feed(R"("}}</tool_call>)");
    parser.finish();
    const auto total = bytes;
    parser.reset();
    constexpr std::string_view next =
        R"(<tool_call><function=f><parameter=p>q"\</parameter></function></tool_call>)"
        R"(```json {"name":"x"}```<tool_call>{?</tool_call>)";
    for (const char c : next) parser.feed({&c, 1});
    parser.finish();
    counting = false;

    test::require(allocations == 0, "heap allocation in the parser");
    test::require(live && total == block.size() * chunks + 8, "buffered or missing argument bytes");
    test::require(calls == 3 && warnings == 1, "unexpected call or warning count");
    return 0;
}
