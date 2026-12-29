#include <mxfp4/repacker.hpp>

#include "check.hpp"
#include "synthetic.hpp"

#include <limits>

using namespace mxfp4;
using namespace synthetic;

namespace {

class VirtualFile final : public Reader {
public:
    VirtualFile(Bytes header, std::uint64_t payload)
        : prefix_(header), size_(header.size() + payload) {}
    std::uint64_t size() const noexcept override { return size_; }
    void read(std::uint64_t offset, MutableBytes bytes) override {
        prefix_.read(offset, bytes); // Any payload read fails.
    }
private:
    MemoryReader prefix_;
    std::uint64_t size_;
};

void bad_pair(std::string dtype, std::string shape, std::size_t count,
              std::string scale_dtype, std::string scale_shape, std::size_t scales) {
    Tensors data;
    if (!dtype.empty()) data.add("x.weight", dtype, shape, Buffer(count));
    if (!scale_dtype.empty()) data.add("x.weight_scale", scale_dtype, scale_shape, Buffer(scales));
    auto input = data.finish();
    MemoryReader source(input);
    parse_header(source); // Valid Safetensors, invalid MXFP4.
    rejects([&] { Mxfp4Repacker invalid(source); });
}

} // namespace

void test() {
    bad_pair("", "", 0, "", "", 0);
    bad_pair("I8", "[32]", 32, "", "", 0);
    bad_pair("", "", 0, "U8", "[1]", 1);
    bad_pair("F16", "[32]", 64, "U8", "[1]", 1);
    bad_pair("I8", "[32]", 32, "I8", "[1]", 1);
    bad_pair("I8", "[31]", 31, "U8", "[1]", 1);
    bad_pair("U8", "[17]", 17, "U8", "[1]", 1);
    bad_pair("U8", "[16]", 16, "U8", "[2]", 2);
    bad_pair("I8", "[0]", 0, "U8", "[0]", 0);
    bad_pair("I8", "[]", 1, "U8", "[]", 1);
    bad_pair("I8", "[1,32]", 32, "U8", "[1]", 1);
    bad_pair("U8", "[2,3,16]", 96, "U8", "[3,2,1]", 6);

    auto no_rows = matrix(0, 32, true);
    MemoryReader empty(no_rows);
    Mxfp4Repacker zero(empty);
    CHECK(zero.output_size() == 0);
    MemoryWriter none({});
    zero.repack(none);
    MemoryReader no_output({});
    zero.verify(no_output);

    // A valid packed input much larger than host memory, with an aligned
    // output size that cannot fit in 64 bits.
    constexpr std::uint64_t rows = std::uint64_t{1} << 59;
    const auto json = R"({"x.weight":{"dtype":"U8","shape":[576460752303423488,16],"data_offsets":[0,9223372036854775808]},"x.weight_scale":{"dtype":"U8","shape":[576460752303423488,1],"data_offsets":[9223372036854775808,9799832789158199296]}})";
    auto prefix = file(json);
    VirtualFile huge(prefix, rows * 17);
    Mxfp4Repacker raw(huge);
    CHECK(raw.output_size() == rows * 17);
    CHECK(raw.entries()[0].scale_offset == prefix.size() + rows * 16);
    rejects([&] { Mxfp4Repacker invalid(huge, {true}); });
    const auto wide_json = R"({"x.weight":{"dtype":"U8","shape":[0,9223372036854775808],"data_offsets":[0,0]},"x.weight_scale":{"dtype":"U8","shape":[0,1],"data_offsets":[0,0]}})";
    auto wide = file(wide_json);
    MemoryReader wide_reader(wide);
    rejects([&] { Mxfp4Repacker invalid(wide_reader); });

    auto bytes = matrix(1, 32, false);
    MemoryReader source(bytes);
    Mxfp4Repacker plan(source);
    Buffer output(17);
    MemoryWriter good(output);
    plan.repack(good);
    MemoryWriter short_writer(MutableBytes(output).first(16));
    rejects([&] { plan.repack(short_writer); });
    CHECK(short_writer.written() == 0);
    MemoryReader short_reader(Bytes(output).first(16));
    rejects([&] { plan.verify(short_reader); });
    MemoryReader long_reader(bytes);
    rejects([&] { plan.verify(long_reader); });
    source.read(source.size(), {});
    rejects([&] { source.read(std::numeric_limits<std::uint64_t>::max(), output); });
    rejects([&] { source.read(source.size() - 1, output); });

    bytes.back() |= 0x80;
    MemoryWriter invalid_writer(output);
    rejects([&] { plan.repack(invalid_writer); });
    MemoryReader result(output);
    rejects([&] { plan.verify(result); });
}
