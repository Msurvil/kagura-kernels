#pragma once

#include "fixtures.hpp"

#include <map>

namespace fixtures {

struct Expected {
    std::string name;
    u32 layer, expert, width;
    u64 blocks, first;
    unsigned weight_seed, scale_seed;
};

inline std::vector<Expected> all_entries() {
    std::vector<Expected> result = {{down, 0, 2, 32, 34, 0, 57, 143}};
    for (u32 i = 0; i < 3; ++i) {
        result.push_back({gate + "_packed", 1, i, 16, 7, i * 7, 15, 83});
        result.push_back({up + "_packed", 1, i, 16, 1006, i * 1006, 21, 99});
    }
    result.push_back({dense, 2, UINT32_MAX, 32, 128, 0, 42, 88});
    return result;
}

inline std::string contents(const fs::path& file) {
    std::ifstream stream(file, std::ios::binary);
    check(bool(stream), "open failed");
    return {std::istreambuf_iterator<char>(stream), {}};
}

// Test-side GGUF parser. No production reader, integer helpers or CRC used
// to compute the expected contents.
struct Cursor {
    std::string bytes;
    std::size_t pos = 0;
    u64 get(unsigned width) {
        u64 x = 0;
        for (unsigned i = 0; i < width; ++i)
            x |= u64(static_cast<unsigned char>(bytes.at(pos++))) << (8 * i);
        return x;
    }
    std::string text() {
        auto n = get(8);
        check(n <= bytes.size() - pos, "bad GGUF string");
        auto s = bytes.substr(pos, n);
        pos += n;
        return s;
    }
    void align() {
        while (pos % 4096) check(get(1) == 0, "bad padding");
    }
};

inline void inspect(const fs::path& file, const std::vector<Expected>& expected) {
    Cursor f{contents(file)};
    check(f.get(4) == 0x46554747 && f.get(4) == 3, "GGUF magic/version");
    auto count = f.get(8);
    check(count == expected.size(), "wrong tensor count");
    auto fields = f.get(8);
    std::map<std::string, std::vector<std::string>> strings;
    std::map<std::string, std::vector<u64>> numbers;
    for (u64 i = 0; i < fields; ++i) {
        auto key = f.text();
        auto type = f.get(4);
        u64 n = 1;
        if (type == 9) {
            type = f.get(4);
            n = f.get(8);
            check(n == count, "bad metadata array length");
        }
        while (n--) {
            if (type == 8) strings[key].push_back(f.text());
            else if (type == 4) numbers[key].push_back(f.get(4));
            else throw std::runtime_error("unexpected metadata type");
        }
    }
    check(numbers["general.alignment"].at(0) == 4096, "wrong alignment");
    u64 cursor = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& item = expected.at(i);
        check(strings["mxpack.weights"].at(i) == item.name &&
              numbers["mxpack.layers"].at(i) == item.layer &&
              numbers["mxpack.experts"].at(i) == item.expert &&
              numbers["mxpack.widths"].at(i) == item.width, "entry metadata/order mismatch");
        check(f.text() == "mx." + std::to_string(i) && f.get(4) == 1, "GGUF tensor info");
        auto n = f.get(8);
        check(n == item.blocks * (item.width + 1) && f.get(4) == 24 && f.get(8) == cursor,
              "wrong GGUF extent/type");
        cursor += (n + 4095) / 4096 * 4096;
    }
    f.align();
    for (const auto& item : expected) {
        check(f.pos % 4096 == 0, "unaligned entry");
        for (u64 i = item.first; i < item.first + item.blocks; ++i) {
            if (f.get(1) != value(i, item.scale_seed)) throw std::runtime_error("scale mismatch");
            for (unsigned j = 0; j < item.width; ++j)
                if (f.get(1) != value(i * item.width + j, item.weight_seed))
                    throw std::runtime_error("weight byte mismatch");
        }
        f.align();
    }
    check(f.pos == f.bytes.size(), "trailing bytes");
}

} // namespace fixtures
