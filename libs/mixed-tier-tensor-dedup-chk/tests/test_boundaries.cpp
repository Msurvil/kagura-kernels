#include "support.hpp"

using namespace test;

int main() {
    Files files;
    const Entry x{"x", {1}, 0, ramp(4)};
    const Entry y{"y", {1}, 0, ramp(4)};
    const auto table = manifest({x});
    const auto gg = gguf({x});
    for (const auto* good : {&table, &gg}) {
        for (std::size_t n = 0; n < good->size(); ++n) {
            auto cut = *good;
            cut.resize(n);
            files.invalid(cut);
        }
        auto invalid = *good;
        invalid[0] = std::byte{0xff};
        files.invalid(invalid);
        invalid = *good;
        patch(invalid, 4, 2, 4);
        files.invalid(invalid);
        invalid = *good;
        patch(invalid, 8, UINT64_MAX);
        files.invalid(invalid);
    }
    files.invalid(manifest({x, x}));
    files.invalid(gguf({x, x}));
    files.invalid(manifest({{"", {1}, 0, ramp(4)}}));
    files.invalid(manifest({{"x", {0}, 0, ramp(4)}}));
    files.invalid(manifest({{"x", {1}, 0, {}}}));
    files.invalid(manifest({{"x", {UINT64_MAX, 2}, 0, ramp(4)}}));
    files.invalid(gguf({{"x", {UINT64_MAX}, 0, ramp(4)}}));

    auto malformed = [&](Bytes input, std::size_t pos, std::uint64_t n, std::size_t width = 8) {
        patch(input, pos, n, width);
        files.invalid(input);
    };
    malformed(table, 16, UINT64_MAX); // Name size.
    malformed(table, 25, 9, 4);       // Rank.
    malformed(table, 41, 56);         // Points into the index.
    malformed(table, 41, UINT64_MAX);
    malformed(table, 49, UINT64_MAX);
    malformed(manifest({x, y}), 82, 101); // Second extent overlaps first, which starts at 98.
    malformed(gg, 49, UINT64_MAX);
    auto unaligned = gg;
    unaligned.resize(100);
    malformed(unaligned, 49, 1);
    malformed(gguf({x, y}), 82, 0);
    malformed(gg, 16, UINT64_MAX);

    Bytes alignment;
    string_field(alignment, "general.alignment");
    number(alignment, 4, 4);
    number(alignment, 3, 4);
    files.invalid(gguf({x}, 1, alignment));
    patch(alignment, alignment.size() - 4, 0, 4);
    files.invalid(gguf({x}, 1, alignment));
    patch(alignment, alignment.size() - 4, 32, 4);
    auto twice = alignment;
    twice.insert(twice.end(), alignment.begin(), alignment.end());
    files.invalid(gguf({x}, 2, twice));
    patch(alignment, alignment.size() - 8, 5, 4);
    files.invalid(gguf({x}, 1, alignment));
    for (unsigned type : {8u, 9u, 10u, 13u}) {
        Bytes kv;
        string_field(kv, "array");
        number(kv, 9, 4);
        number(kv, type, 4);
        number(kv, UINT64_MAX);
        files.invalid(gguf({x}, 1, kv));
    }

#ifdef __linux__
    // Exercise a multi-GiB seek with a sparse hole and four actual payload bytes.
    constexpr std::uint64_t offset = (std::uint64_t{1} << 32) + 123;
    auto header = table;
    header.resize(57);
    patch(header, 41, offset);
    const auto path = files.write(header);
    {
        std::ofstream out(path, std::ios::binary | std::ios::in | std::ios::out);
        out.seekp(static_cast<std::streamoff>(offset));
        out.write("\0\1\2\3", 4);
        CHECK(out.good());
    }
    std::array archives{Archive(path), Archive(files.write(table))};
    Verifier verifier(2);
    Events events;
    CHECK(verifier.verify(archives, events).duplicate_bytes == 4);
    CHECK(events.refs.size() == 1);
    CHECK(events.refs[0].primary.offset == offset);
#endif
}
