#include "support.hpp"

#include <cstdlib>
#include <new>

namespace {

std::size_t calls = 0;

void* allocate(std::size_t size) {
    ++calls;
    if (void* data = std::malloc(size == 0 ? 1 : size)) {
        return data;
    }
    throw std::bad_alloc();
}

} // namespace

void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

int main() {
    using namespace test;
    Files files;
    const std::string name(1024, 'g');
    const auto raw = ramp(Verifier::chunk_size * 3 + 5);
    const Entry gate{name, {raw.size()}, 24, raw};
    const Entry source{"dense", {4}, 24, bytes("abcd")};
    const Entry edited{"dense", {4}, 24, bytes("abce")};
    const Entry reshaped{"dense", {2, 2}, 24, bytes("abce")};
    std::array inputs{
        Archive(files.write(manifest({gate, source}))),
        Archive(files.write(manifest({edited, gate}))),
        Archive(files.write(manifest({gate, edited}))),
        Archive(files.write(manifest({reshaped})))};
    Verifier verifier(inputs.size());
    Sink discard;
    const auto before = calls;
    const auto first = verifier.verify(inputs, discard);
    const auto second = verifier.verify(inputs, discard);
    CHECK(calls == before);
    CHECK(first == second);
    CHECK(first.shared_tensors == 3);
    CHECK(first.unique_tensors == 4);
    CHECK(first.differences == 4);
    CHECK(first.duplicate_bytes == raw.size() * 2 + 4);
}
