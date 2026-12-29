#include "support.hpp"

#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

namespace fx {
std::size_t calls = 0;
bool counting = false;

void* allocate(std::size_t n) {
    if (counting) ++calls;
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t n, std::size_t alignment) {
    if (n > std::numeric_limits<std::size_t>::max() - alignment - sizeof(void*))
        throw std::bad_alloc();
    auto space = n + alignment;
    auto* start = static_cast<char*>(fx::allocate(space + sizeof(void*)));
    void* ptr = start + sizeof(void*);
    std::align(alignment, n, ptr, space);
    std::memcpy(static_cast<char*>(ptr) - sizeof(void*), &start, sizeof(start));
    return ptr;
}

void aligned_release(void* p) {
    if (!p) return;
    char* original;
    std::memcpy(&original, static_cast<char*>(p) - sizeof(void*), sizeof(original));
    std::free(original);
}
} // namespace fx

void* operator new(std::size_t n) { return fx::allocate(n); }
void* operator new[](std::size_t n) { return fx::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) {
    return fx::aligned_allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return fx::aligned_allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p, std::align_val_t) noexcept { fx::aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { fx::aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { fx::aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { fx::aligned_release(p); }

int main() {
    fx::Temp temp;
    const std::string name(120, 'q');
    const auto left = fx::safe({{name, "BF16", {32768}, fx::repeated(1, 32768, true)}});
    const auto right = fx::gguf({{name, 8, {32768}, fx::Bytes(1024 * 34)}});
    ggdiff::Archive a(fx::write(temp.file("a"), left)), b(fx::write(temp.file("b"), right));
    fx::counting = true;
    double total = 0;
    for (unsigned i = 0; i < 32; ++i) {
        const auto m = ggdiff::compare_tensor(a, a.tensors()[0], b, b.tensors()[0], {1000, i});
        total += m.rmse;
    }
    fx::counting = false;
    CHECK(total == 32);
    CHECK(fx::calls == 0);
}
