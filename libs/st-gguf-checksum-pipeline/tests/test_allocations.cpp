#include "support.hpp"
#include <cstdlib>
#include <new>

namespace {
bool tracking = false;
std::size_t calls = 0, total = 0;
}

void* operator new(std::size_t n) {
    if (tracking) {
        ++calls;
        total += n;
    }
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace stgguf;
    std::array<std::uint8_t, 4096> input{}, output{};
    Sha256 hash;
    tracking = true;
    for (int pass = 0; pass < 256; ++pass) {
        for (auto target : {Target::f16, Target::mxfp8, Target::q8_0}) {
            auto count = convert_chunk(DType::f32, target, input, output);
            hash.update(input);
            hash.update(std::span(output).first(count));
            test::check(hex_digest(hash.digest())[0] != 0);
        }
    }
    tracking = false;
    test::check(calls == 0);

    test::Dir dir("alloc");
    const test::Paths paths{dir / "in"};
    const auto out = dir / "out";
    auto measure = [&](unsigned count) {
        std::string header = "{";
        for (unsigned i = 0; i < count; ++i) {
            if (i) header += ',';
            header += test::field("row" + std::to_string(i), "F32", "32", 128 * i, 128 * (i + 1));
        }
        test::shard(paths[0], header + "}", std::string(128 * count, '\0'));
        calls = total = 0;
        tracking = true;
        auto stats = stgguf::convert(paths, out, {Target::q8_0});
        tracking = false;
        test::check(stats.complete && stats.written_tensors == count);
        test::check(total >= stats.peak_buffer_bytes && total <= memory_limit);
        test::fs::remove(out);
        test::fs::remove(dir / "out.ndjson");
        return calls;
    };
    const auto once = measure(1);
    test::check(measure(32) == once);
}
