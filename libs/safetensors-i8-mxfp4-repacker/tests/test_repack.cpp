#include <mxfp4/repacker.hpp>

#include "check.hpp"
#include "synthetic.hpp"

#include <algorithm>
#include <cstring>

using namespace mxfp4;
using namespace synthetic;

static Buffer convert(const Mxfp4Repacker& plan) {
    Buffer output(static_cast<std::size_t>(plan.output_size()), 0xcc);
    MemoryWriter writer(output);
    plan.repack(writer);
    CHECK(writer.written() == output.size());
    MemoryReader reader(output);
    plan.verify(reader);
    return output;
}

static void check_inverse(const Mxfp4Repacker& plan, const Buffer& output, bool aligned) {
    const Codec scalar(Backend::scalar);
    std::size_t cursor = static_cast<std::size_t>(plan.data_start());
    for (const auto& tensor : plan.entries()) {
        CHECK(cursor == plan.data_start() + tensor.offset);
        std::size_t index = 0;
        for (std::size_t row = 0; row < tensor.rows; ++row) {
            const auto begin = cursor;
            if (aligned) CHECK(begin % 64 == 0);
            for (std::size_t b = 0; b < tensor.blocks_per_row; ++b) {
                Block block{};
                CHECK(cursor + sizeof(block) <= output.size());
                std::memcpy(&block, output.data() + cursor, sizeof(block));
                CHECK(block.scale == scale(index / 32));
                const auto codes = scalar.unpack(block);
                for (const auto value : codes) CHECK(value == code(index++));
                cursor += sizeof(block);
            }
            if (aligned) while (cursor % 64) CHECK(output.at(cursor++) == 0);
            CHECK(cursor - begin == tensor.row_stride);
        }
    }
    CHECK(cursor == output.size());
}

void test() {
    Tensors tensors;
    tensors.matrix("z", 3, 32, false);
    tensors.add("other.bias", "F32", "[2]", Buffer(8));
    tensors.matrix(R"(a\"b\\c\u0004)", 2, 64, true);
    const auto bytes = tensors.finish();
    MemoryReader input(bytes);

    for (bool aligned : {false, true}) {
        for (bool manifest : {false, true}) {
            Mxfp4Repacker plan(input, {aligned, manifest});
            CHECK(plan.entries().size() == 2);
            const auto& first = plan.entries().front();
            const auto& last = plan.entries().back();
            CHECK(first.name == "a\"b\\c\x04.weight" && first.packed_input);
            CHECK(first.shape[1] == 64 && first.rows == 2);
            CHECK(last.name == "z.weight" && !last.packed_input);
            CHECK(last.offset == (aligned ? 128u : 68u));
            CHECK(plan.output_size() - plan.data_start() == (aligned ? 320u : 119u));
            auto output = convert(plan);
            check_inverse(plan, output, aligned);
            if (manifest) {
                CHECK(length(output) + 8 == plan.data_start());
                std::string expected = R"({"format":"MXFP4","version":1,"row_alignment":)";
                expected += aligned ? "64" : "1";
                expected += R"(,"tensors":[{"name":"a\"b\\c\u0004.weight","source_dtype":"U8","shape":[2,64],"offset":0,"row_stride":)";
                expected += aligned ? "64" : "34";
                expected += R"(},{"name":"z.weight","source_dtype":"I8","shape":[3,32],"offset":)";
                expected += aligned ? "128,\"row_stride\":64}]}" : "68,\"row_stride\":17}]}";
                if (aligned) while ((expected.size() + 8) % 64) expected += ' ';
                CHECK(expected.size() == length(output));
                CHECK(std::equal(expected.begin(), expected.end(), output.begin() + 8));
            } else {
                CHECK(plan.data_start() == 0);
            }
            // Every byte is significant, including padding and the length prefix.
            MemoryReader reader(output);
            for (auto& byte : output) {
                byte ^= 1;
                rejects([&] { plan.verify(reader); });
                byte ^= 1;
            }
        }
    }

    // Identical logical tensors must produce the same bytes in both layouts.
    for (const auto cols : {32u, 2048u, 32768u, 32800u}) {
        auto packed = matrix(3, cols, true);
        auto unpacked = matrix(3, cols, false);
        MemoryReader a(packed), b(unpacked);
        for (bool aligned : {false, true}) {
            Mxfp4Repacker a_plan(a, {aligned, false, Backend::scalar});
            Mxfp4Repacker b_plan(b, {aligned, false});
            const auto output = convert(b_plan);
            CHECK(output == convert(a_plan));
            check_inverse(b_plan, output, aligned);
        }
    }

    Tensors ranks;
    ranks.add("v.weight", "I8", "[32]", Buffer(32, 8));
    ranks.add("w.weight", "U8", "[2,3,16]", Buffer(96, 0x7f));
    ranks.add("w.weight_scale", "U8", "[2,3,1]", Buffer(6, 0));
    ranks.add("v.weight_scale", "U8", "[1]", Buffer(1, 255));
    const auto mixed = ranks.finish();
    MemoryReader reader(mixed);
    Mxfp4Repacker plan(reader);
    CHECK(plan.entries()[1].rows == 6 && plan.entries()[1].shape[2] == 32);
    auto out = convert(plan);
    CHECK(out.size() == 119 && out[0] == 255 && out[1] == 0x88 && out.back() == 0x7f);
    out[1] = 0x80; // NaN dequantizes identically, but the sign code changed.
    MemoryReader changed(out);
    rejects([&] { plan.verify(changed); });
}
