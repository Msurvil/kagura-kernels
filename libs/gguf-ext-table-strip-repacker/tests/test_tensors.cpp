#include "harness.hpp"

using namespace gguf;

namespace {

void wire_layout() {
    // One f32 vector of length two. No alignment key, padding after byte 56.
    test::Memory input;
    input.data.resize(72);
    std::memcpy(input.data.data(), "GGUF", 4);
    input.patch(4, 3, 4);
    input.patch(8, 1, 8);
    input.patch(24, 1, 8);
    input.patch(32, 'a', 1);
    input.patch(33, 1, 4);
    input.patch(37, 2, 8);
    input.patch(64, 0x800000007fc12345ULL, 8);
    const auto h = inspect(input);
    CHECK(h.tensor_table == 24 && h.table_end == 57 && h.data_offset == 64);
    const auto tensor = Decoder(input, h.order, 24).tensor();
    CHECK(tensor.name() == "a" && tensor.rank == 1 && tensor.dimensions[0] == 2);
    CHECK(tensor.offset == 0 && tensor.type == 0 && tensor.payload_bytes() == 8);
    test::Memory result;
    Repacker().repack(input, result, {});
    input.data.resize(96);
    CHECK(result.data == input.data);
}

void layouts() {
    struct DimensionCase { unsigned id, width, bytes; };
    constexpr DimensionCase cases[] = {
        {0,1,4}, {1,1,2}, {24,1,1}, {25,1,2}, {26,1,4}, {27,1,8}, {28,1,8}, {30,1,2},
        {2,32,18}, {3,32,20}, {6,32,22}, {7,32,24}, {8,32,34}, {9,32,36},
        {10,256,84}, {11,256,110}, {12,256,144}, {13,256,176}, {14,256,210},
        {15,256,292}, {16,256,66}, {17,256,74}, {18,256,98}, {19,256,50}, {20,32,18},
        {21,256,110}, {22,256,82}, {23,256,136}, {29,256,56}, {34,256,54}, {35,256,66},
        {39,32,17}, {40,64,36}, {41,128,18}
    };
    const std::string name(64, 'x');
    for (auto c : cases) {
        std::array<std::uint64_t, 4> dims{2 * c.width, 2, 3, 5};
        Tensor t(name, dims, c.id, 4096);
        CHECK(t.payload_bytes() == 60 * c.bytes);
        CHECK(t.info_bytes() == 120);
        test::Memory encoded;
        Encoder(encoded).tensor(t);
        const auto parsed = Decoder(encoded, std::endian::little).tensor();
        CHECK(parsed.offset == 4096 && parsed.name() == name && parsed.type == c.id);
        CHECK(parsed.dimensions == dims && parsed.rank == 4);
        if (c.width > 1) {
            // The total element count alone cannot decide row validity.
            t.dimensions[0] = c.width / 2;
            test::rejects([&]{ t.payload_bytes(); });
        }
    }
}

void batch_boundary() {
    test::Memory input;
    Encoder w(input);
    constexpr std::uint64_t n = 4100;
    w.header(n, 0);
    std::size_t last = 0;
    for (std::uint64_t i = 0; i < n; ++i) {
        last = static_cast<std::size_t>(w.position());
        w.tensor(Tensor(std::to_string(10000 + i), std::array<std::uint64_t, 1>{1},
                        24, (n - 1 - i) * 32));
    }
    const auto end = static_cast<std::size_t>(w.position());
    w.pad_to(32);
    input.data.resize(input.data.size() + n * 32);
    CHECK(inspect(input).tensor_count == n);
    input.patch(end - 8, (n - 1) * 32, 8);
    test::rejects([&]{ inspect(input); });
    input.patch(end - 8, 0, 8);
    std::memcpy(input.data.data() + last + 8, "10000", 5);
    test::rejects([&]{ inspect(input); });
}

} // namespace

int main() {
    wire_layout();
    layouts();
    batch_boundary();
    CHECK(aligned(0, 4096) == 0 && aligned(4096, 4096) == 4096);
    CHECK(aligned(4097, 4096) == 8192 && aligned(41, 24) == 48);
    test::rejects([]{ aligned(UINT64_MAX, 32); });
    test::rejects([]{ aligned(1, 0); });
    test::rejects([]{ aligned(1, 7); });
}
