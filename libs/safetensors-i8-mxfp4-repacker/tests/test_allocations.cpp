#include <mxfp4/repacker.hpp>

#include "check.hpp"
#include "synthetic.hpp"

#include <cstdlib>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {

thread_local bool measuring = false;
thread_local std::size_t allocations = 0;

void* counted(void* p) {
    if (!p) throw std::bad_alloc();
    if (measuring) ++allocations;
    return p;
}

} // namespace

void* operator new(std::size_t n) { return counted(std::malloc(n ? n : 1)); }
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    const auto a = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    return counted(_aligned_malloc(n ? n : 1, a));
#else
    if (n > static_cast<std::size_t>(-1) - a) throw std::bad_alloc();
    return counted(std::aligned_alloc(a, n ? (n + a - 1) / a * a : a));
#endif
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

using namespace mxfp4;

class BoundedReader final : public Reader {
public:
    explicit BoundedReader(Bytes bytes) : reader_(bytes) {}
    std::uint64_t size() const noexcept override { return reader_.size(); }
    void read(std::uint64_t offset, MutableBytes bytes) override {
        if (streaming) {
            CHECK(bytes.size() <= 32768);
            ++reads;
        }
        reader_.read(offset, bytes);
    }
    bool streaming = false;
    std::size_t reads = 0;

private:
    MemoryReader reader_;
};

void test() {
    synthetic::Tensors data;
    data.matrix("expert.0", 11, 32800, false);
    data.matrix("expert.1", 21, 2304, true);
    const auto input = data.finish();
    for (auto backend : {Backend::scalar, Backend::automatic}) {
        for (bool aligned : {false, true}) {
            BoundedReader source(input);
            Mxfp4Repacker plan(source, {aligned, true, backend});
            synthetic::Buffer output(static_cast<std::size_t>(plan.output_size()));
            source.streaming = true;
            MemoryWriter writer(output);
            BoundedReader result(output);
            result.streaming = true;
            allocations = 0;
            measuring = true;
            plan.repack(writer);
            plan.verify(result);
            measuring = false;
            CHECK(allocations == 0);
            CHECK(writer.written() == output.size());
            CHECK(source.reads > 40 && result.reads > 10);
        }
    }
}
