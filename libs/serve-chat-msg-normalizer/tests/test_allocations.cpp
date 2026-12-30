#include "check.hpp"

#include <cstring>
#include <limits>
#include <memory>
#include <new>

namespace test {

std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* block = std::malloc(bytes == 0 ? 1 : bytes)) {
        return block;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t bytes, std::align_val_t alignment) {
    const auto align = static_cast<std::size_t>(alignment);
    const auto extra = sizeof(void*) + align;
    if (bytes > std::numeric_limits<std::size_t>::max() - extra) {
        throw std::bad_alloc{};
    }
    void* base = test::allocate(bytes + extra);
    void* address = static_cast<char*>(base) + sizeof(void*);
    auto space = bytes + align;
    void* result = std::align(align, bytes, address, space);
    std::memcpy(static_cast<char*>(result) - sizeof(void*), &base, sizeof(void*));
    return result;
}

void free_aligned(void* address) noexcept {
    if (address) {
        void* base;
        std::memcpy(&base, static_cast<char*>(address) - sizeof(void*), sizeof(void*));
        std::free(base);
    }
}

} // namespace test

void* operator new(std::size_t bytes) { return test::allocate(bytes); }
void* operator new[](std::size_t bytes) { return test::allocate(bytes); }
void* operator new(std::size_t bytes, std::align_val_t a) { return test::allocate_aligned(bytes, a); }
void* operator new[](std::size_t bytes, std::align_val_t a) { return test::allocate_aligned(bytes, a); }
void operator delete(void* block) noexcept { std::free(block); }
void operator delete[](void* block) noexcept { std::free(block); }
void operator delete(void* block, std::size_t) noexcept { std::free(block); }
void operator delete[](void* block, std::size_t) noexcept { std::free(block); }
void operator delete(void* block, std::align_val_t) noexcept { test::free_aligned(block); }
void operator delete[](void* block, std::align_val_t) noexcept { test::free_aligned(block); }
void operator delete(void* block, std::size_t, std::align_val_t) noexcept { test::free_aligned(block); }
void operator delete[](void* block, std::size_t, std::align_val_t) noexcept { test::free_aligned(block); }

int main() {
    cn::Normalizer normalizer;
    cn::Renderer renderer;
    cn::BudgetTruncator truncator;
    const Message input[] = {{Role::System, "a fairly long first system instruction"},
        {Role::User, "the beginning of the first request"}, Message::image("left", 500),
        {Role::System, "a second instruction"}, {Role::Assistant, "looking"},
        Message::call("a", "first"), Message::call("b", "second"),
        Message::result("b", "second answer"), Message::result("a", "first answer"),
        {Role::User, "a second question with several components"},
        {Role::User, "and one last detail"}, {Role::Assistant, "yes"},
        {Role::User, "anything else?"}};

    auto exercise = [&] {
        const auto history = normalizer.normalize(input);
        CHECK(history.status());
        for (auto format : {cn::Format::ChatML, cn::Format::RoleTags}) {
            const auto full = renderer.render(history, {format});
            CHECK(full.status());
            const auto plain = truncator.truncate(full, {500});
            CHECK(plain.status() && plain.omitted_exchanges() == 1);
            const auto summary = truncator.truncate(full, {500, cn::Strategy::SlidingSummaryWindow});
            CHECK(summary.summarized() && summary.total_tokens() <= 500);
        }
    };
    exercise();
    const auto before = test::allocations;
    CHECK(before > 0);
    for (int pass = 0; pass < 1000; ++pass) {
        exercise();
    }
    CHECK(test::allocations == before);
}
