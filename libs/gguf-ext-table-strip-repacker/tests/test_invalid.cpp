#include "harness.hpp"

using namespace gguf;
using test::Memory;

namespace {

void corruptions() {
    const auto original = test::sample(std::endian::little, 32);
    const auto h = inspect(original);
    // Every proper prefix loses either some structure or a required payload byte.
    auto cut = original;
    while (!cut.data.empty()) {
        cut.data.pop_back();
        test::rejects([&]{ inspect(cut); });
    }
    auto bad = [&](std::uint64_t field, std::uint64_t value, unsigned width = 8) {
        auto file = original;
        file.patch(static_cast<std::size_t>(field), value, width);
        test::rejects([&]{ inspect(file); });
    };
    bad(0, 0, 4);
    bad(4, 2, 4);
    bad(8, UINT64_MAX);
    bad(16, UINT64_MAX);
    bad(24, UINT64_MAX);
    bad(32, 0, 1);
    bad(47, 13, 4);
    bad(51, UINT64_MAX);
    bad(h.alignment_value - 4, static_cast<unsigned>(Type::f32), 4);
    bad(h.alignment_value, 0, 4);
    bad(h.alignment_value, 31, 4);
    const auto first = h.tensor_table;
    bad(first, 65);
    bad(first, 0);
    bad(first + 8, 0, 1);
    bad(first + 12, 0, 4);
    bad(first + 12, 5, 4);
    bad(first + 16, UINT64_MAX);
    bad(first + 24, 0);
    bad(first + 32, 999, 4);
    bad(first + 32, 4, 4);
    bad(first + 32, 2, 4);
    bad(first + 36, UINT64_MAX - 31);
    bad(first + 36, 1);
    bad(first + 36, 64);
    bad(first + 36, 0);
    bad(first + 36, 512);
    bad(h.table_end - 28, 0x64616568, 4); // duplicate "head"

    Memory truncated, untouched;
    truncated.data = original.data;
    truncated.data.pop_back();
    StripFilter all;
    all.add_glob("*");
    test::rejects([&]{ Repacker().repack(truncated, untouched, all); });
    CHECK(untouched.size() == 0);
}

void metadata_errors() {
    auto invalid = [](auto write) {
        Memory file;
        Encoder w(file);
        w.header(0, 1);
        write(w);
        test::rejects([&]{ inspect(file); });
    };
    invalid([](Encoder& w){ w.key("v", Type::boolean); w.scalar<std::uint8_t>(2); });
    invalid([](Encoder& w){
        w.key("v", Type::array);
        w.array(Type::boolean, 2);
        w.scalar<std::uint16_t>(0xff00);
    });
    invalid([](Encoder& w){
        w.key("v", Type::array);
        w.scalar<std::uint32_t>(99);
        w.scalar<std::uint64_t>(0);
    });
    for (auto type : {Type::u64, Type::string, Type::array, Type::boolean}) {
        invalid([&](Encoder& w){
            w.key("v", Type::array);
            w.array(type, UINT64_MAX);
        });
    }
    for (unsigned depth : {max_array_depth, max_array_depth + 1}) {
        Memory file;
        Encoder w(file);
        w.header(0, 1);
        w.key("v", Type::array);
        for (unsigned j = 1; j < depth; ++j) w.array(Type::array, 1);
        w.array(Type::u8, 0);
        if (depth == max_array_depth) CHECK(inspect(file).metadata_count == 1);
        else test::rejects([&]{ inspect(file); });
    }

    Memory dup;
    Encoder writer(dup);
    writer.header(0, 2);
    test::alignment(writer, 32);
    test::alignment(writer, 4096);
    test::rejects([&]{ inspect(dup); });
    test::rejects([&]{ writer.key("", Type::u8); });
    test::rejects([&]{ writer.key(std::string(65536, 'k'), Type::u8); });
    test::rejects([&]{ writer.array(static_cast<Type>(99), 0); });
    test::rejects([&]{ writer.header(0, 0); });
}

} // namespace

int main() {
    corruptions();
    metadata_errors();
}
