#include "memory.hpp"

using namespace test;

namespace {
enum class Fault { read_error, zero_read, excess_read, zero_write, excess_write, write_error,
                   changed_buffer, checkpoint_error, pause };

struct Broken : Memory {
    Fault fault;

    explicit Broken(Fault mode) : Memory(200000), fault(mode) {}

    std::size_t read(std::span<std::byte> out) override {
        if (read_at > 0) {
            if (fault == Fault::read_error) throw std::runtime_error("read failed");
            if (fault == Fault::zero_read) return 0;
            if (fault == Fault::excess_read) return out.size() + 1;
        }
        return Memory::read(out);
    }
    std::size_t write(std::span<const std::byte> in) override {
        if (fault == Fault::write_error) throw std::runtime_error("write failed");
        if (fault == Fault::zero_write) return 0;
        if (fault == Fault::excess_write) return in.size() + 1;
        if (fault == Fault::changed_buffer && written == 0) {
            // Inject a fault after the hasher handed this mutable slot to the writer.
            const_cast<std::byte&>(in.front()) ^= std::byte{1};
        }
        return Memory::write(in);
    }
    bool checkpoint(std::uint64_t offset, const Digest& digest) override {
        if (fault == Fault::checkpoint_error) throw std::runtime_error("commit failed");
        Memory::checkpoint(offset, digest);
        return fault != Fault::pause;
    }
};
} // namespace

int main() {
    auto options = settings();
    options.buffer_count = 2;
    detail::Pool pool(options);
    for (auto mode : {Fault::read_error, Fault::zero_read, Fault::excess_read, Fault::zero_write,
                      Fault::excess_write, Fault::write_error, Fault::changed_buffer,
                      Fault::checkpoint_error}) {
        Broken io(mode);
        rejects([&] { (void)detail::pump(io, pool, io.source.size(), 34001, {}); });
        CHECK(io.commits == 0);
    }

    Broken io(Fault::pause);
    const auto result = detail::pump(io, pool, io.source.size(), 34001, {});
    CHECK(result.paused && io.commits == 1 && result.offset == 34001);
    CHECK(result.digest == hash(std::span(io.source).first(34001)));
    CHECK(io.read_at <= io.written + options.buffer_size * (options.buffer_count - 1));
}
