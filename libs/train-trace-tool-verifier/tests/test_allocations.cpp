#include "test.hpp"

#include <limits>
#include <new>
#include <string>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc{};
}

void* aligned_allocate(std::size_t bytes, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (bytes == 0) bytes = 1;
#ifdef _WIN32
    void* p = _aligned_malloc(bytes, a);
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - (a - 1)) throw std::bad_alloc{};
    void* p = std::aligned_alloc(a, ((bytes + a - 1) / a) * a);
#endif
    if (p) return p;
    throw std::bad_alloc{};
}

void aligned_release(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }

int main() {
    using namespace test;
    const Field fields[]{{"n", Type::integer}};
    const ToolSchema schema[]{{"lookup", fields}};
    const Options options{schema, true, Mode::trim_incomplete_turn};
    const auto json = R"({"\u006e":42,"list":[{"valid":true}],"k":"a long string value"})";
    const auto wrong = R"({"n":false})";
    Step trace[]{user(0), answer(1), user(2), call(3, "a", json),
                 call(4, "b", json), result(5, "b"), result(6), answer(7)};
    std::array<std::string, 65> ids;
    std::array<Step, 132> wide;
    wide.front() = user(0);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = std::to_string(i);
        wide[i + 1] = call(i + 1, ids[i], json);
        wide[i + 66] = result(i + 66, ids[i]);
    }
    wide.back() = answer(131);
    std::string many_keys = "{";
    for (const auto& id : ids) many_keys += "\"" + id + "\":[],";
    many_keys += "\"n\":42}";
    wide[1].arguments = many_keys;
    Diagnostic log[16];
    DatasetHealth health;
    const auto baseline = allocations;
    CHECK(verify(wide, options, log).verdict == Verdict::accepted);
    for (int i = 0; i < 1000; ++i) {
        health.add(verify(trace, options, log));
        health.add(verify(std::span(trace).first(5), options, log));
        trace[3].arguments = i % 2 ? "{" : wrong;
        trace[6].id = "missing";
        health.add(verify(trace, options, log));
        trace[3].arguments = json;
        trace[6].id = "a";
    }
    CHECK(allocations == baseline);
    CHECK(health.accepted == 1000 && health.repaired == 1000 && health.rejected == 1000);
    CHECK(health.issues[Code::INVALID_JSON_ARGS] == 500);
    CHECK(health.issues[Code::SCHEMA_MISMATCH] == 500);
}
