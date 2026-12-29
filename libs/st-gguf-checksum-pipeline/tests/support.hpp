#pragma once

#include <stgguf/pipeline.hpp>
#include <stgguf/sha256.hpp>
#include <bit>
#include <chrono>
#include <fstream>
#include <iostream>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>

namespace test {
namespace fs = std::filesystem;
using Paths = std::vector<fs::path>;

inline void check(bool condition, std::source_location where = std::source_location::current()) {
    if (!condition) throw std::runtime_error(std::string(where.file_name()) + " line " +
                                            std::to_string(where.line()) + " failed");
}

template<class F>
void rejects(F&& run, std::source_location where = std::source_location::current()) {
    try {
        run();
    } catch (const std::exception&) {
        return;
    }
    test::check(false, where);
}

struct Dir {
    fs::path path;
    explicit Dir(const std::string& tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("stgguf-" + tag + "-" + std::to_string(stamp));
        test::check(fs::create_directory(path));
    }
    ~Dir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
    fs::path operator/(const std::string& file) const { return path / file; }
};

inline void write_file(const fs::path& path, std::string_view data) {
    std::ofstream file(path, std::ios::binary);
    file.write(data.data(), static_cast<std::streamsize>(data.size()));
    file.close();
    test::check(file.good());
}

inline std::string read_file(const fs::path& path) {
    std::string data(static_cast<std::size_t>(fs::file_size(path)), '\0');
    std::ifstream file(path, std::ios::binary);
    file.read(data.data(), static_cast<std::streamsize>(data.size()));
    test::check(file.good());
    return data;
}

inline std::string le(std::uint64_t value, unsigned n = 8) {
    std::string result;
    for (unsigned i = 0; i < n; ++i) result += static_cast<char>((value >> (i * 8)) & 255);
    return result;
}

inline std::string f32(float f) { return test::le(std::bit_cast<std::uint32_t>(f), 4); }
inline std::string bf16(float f) { return test::f32(f).substr(2); }

inline std::string field(std::string key, std::string dtype, std::string shape,
                         std::uint64_t start, std::uint64_t end) {
    return "\"" + key + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" + shape +
           "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(end) + "]}";
}

inline void shard(const fs::path& path, std::string header, const std::string& payload) {
    header.append((8 - header.size() % 8) % 8, ' ');
    test::write_file(path, test::le(header.size()) + header + payload);
}

inline std::span<const std::uint8_t> view(std::string_view data) {
    return {reinterpret_cast<const std::uint8_t*>(data.data()), data.size()};
}

inline std::string hex(const stgguf::Digest& value) {
    const auto text = stgguf::hex_digest(value);
    return {text.data(), text.size()};
}

inline std::string hash(std::string_view data) {
    stgguf::Sha256 h;
    h.update(test::view(data));
    return test::hex(h.digest());
}

inline Paths archive(const Dir& dir) {
    Paths paths{dir / "a.st", dir / "b.st", dir / "c.st"};
    for (unsigned i = 0; i < paths.size(); ++i) {
        std::string payload;
        for (int j = -32; j < 32; ++j) {
            float f = static_cast<float>(j) * static_cast<float>(i + 1) / 8;
            payload += i == 1 ? test::bf16(f) : test::f32(f);
        }
        auto n = std::to_string(i);
        auto first = test::field("weight" + n, i == 1 ? "BF16" : "F32", "2,32", 0, payload.size());
        auto last = test::field("tag" + n, "U8", "3", payload.size(), payload.size() + 3);
        test::shard(paths[i], "{" + last + "," + first + "}", payload + "abc");
    }
    return paths;
}
} // namespace test
