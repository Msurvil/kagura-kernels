#include "harness.hpp"

#include <cstdlib>
#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t n) {
    ++allocations;
    if (auto* ptr = std::malloc(n ? n : 1)) return ptr;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {

using namespace gguf;
constexpr std::uint64_t removed = std::uint64_t{8} << 30;
constexpr std::size_t chunk = 4 * 1024 * 1024;
constexpr std::uint64_t start = 32768;
static_assert(Repacker::buffer_size == chunk);

std::byte pattern(std::uint64_t index) {
    return static_cast<std::byte>((index * 53 + (index >> 18)) & 255);
}

// A logical file with an 8 GiB embedding and an observable payload above 2^32.
class VirtualFile final : public Input {
public:
    explicit VirtualFile(std::size_t kept) : kept_(kept) {
        Encoder w(prefix_);
        w.header(2, 1);
        test::alignment(w, start);
        w.tensor(Tensor("external", std::array<std::uint64_t, 2>{4096, 1048576}, 1, 0));
        w.tensor(Tensor("keep", std::array<std::uint64_t, 1>{kept}, 24, removed));
        w.pad_to(start);
        CHECK(prefix_.size() == start);
    }

    std::uint64_t size() const override { return start + removed + kept_; }
    void read_at(std::uint64_t offset, std::span<std::byte> dst) const override {
        CHECK(dst.size() <= chunk);
        if (offset < start) {
            prefix_.read_at(offset, dst);
            return;
        }
        CHECK(offset >= start + removed && offset + dst.size() <= size());
        ++transfers;
        for (auto& b : dst) b = pattern(offset++ - start - removed);
    }
    mutable unsigned transfers = 0;

private:
    std::size_t kept_;
    test::Memory prefix_;
};

void large_metadata() {
    test::Memory file, result;
    Encoder writer(file);
    writer.header(0, 2);
    writer.key("tokenizer.bytes", Type::array);
    writer.array(Type::u8, chunk + 23);
    std::vector<std::byte> data(chunk + 23);
    for (std::size_t i = 0; i < data.size(); ++i) data[i] = pattern(i);
    writer.bytes(data);
    test::alignment(writer, 32);
    writer.pad_to(32);
    result.data.reserve(file.data.size() + 4096);
    Repacker worker;
    StripFilter filter;
    const auto initial = allocations;
    const auto r = worker.repack(file, result, filter, {4096});
    worker.verify(file, result, filter, {4096});
    CHECK(allocations == initial);
    const auto h = inspect(result);
    CHECK(h.alignment == 4096 && r.bytes_after == result.size());
    CHECK(h.alignment_value > chunk);
    CHECK(file.text({24, h.alignment_value - 24}) == result.text({24, h.alignment_value - 24}));
}

void run(std::size_t length) {
    const VirtualFile source(length);
    test::Memory result;
    result.data.reserve(length + 8192);
    StripFilter filter;
    filter.add_exact("external");
    Repacker worker;
    const auto initial = allocations;
    const auto plan = dry_run(source, filter, {4096});
    CHECK(source.transfers == 0);
    const auto actual = worker.repack(source, result, filter, {4096});
    CHECK(source.transfers == (length + chunk - 1) / chunk);
    worker.verify(source, result, filter, {4096});
    CHECK(allocations == initial);

    CHECK(actual.bytes_before == source.size() && actual.bytes_after == plan.bytes_after);
    CHECK(result.size() == 4096 + aligned(length, 4096));
    CHECK(plan.saved_ratio > 0.99 && inspect(result).data_offset == 4096);
    for (std::size_t i = 0; i < length; ++i) CHECK(result.data[4096 + i] == pattern(i));
}

} // namespace

int main() {
    large_metadata();
    for (auto length : {chunk - 1, chunk, chunk + 1, 2 * chunk + 17}) run(length);
}
