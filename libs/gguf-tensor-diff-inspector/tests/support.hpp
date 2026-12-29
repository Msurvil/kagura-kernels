#pragma once

#include "ggdiff/report.hpp"

#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace fx {

using Bytes = std::vector<std::uint8_t>;
using u64 = std::uint64_t;
using Path = std::filesystem::path;

inline void check(bool ok, const char* expr, int line) {
    if (!ok) throw std::runtime_error("line " + std::to_string(line) + " failed: " + expr);
}

template<class F> bool rejected(F f) {
    try { f(); }
    catch (const std::runtime_error&) { return true; }
    return false;
}

inline bool near(double x, double y, double tolerance = 1e-12) {
    return std::abs(x - y) <= tolerance * (1 + std::abs(y));
}

struct Temp {
    Path dir;
    Temp() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            dir = std::filesystem::temp_directory_path() /
                ("ggdiff-test-" + std::to_string(now) + "-" + std::to_string(i));
            if (std::filesystem::create_directory(dir)) return;
        }
        throw std::runtime_error("cannot allocate temporary directory");
    }
    ~Temp() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    Path file(std::string_view name) const { return dir / name; }
};

inline void put(Bytes& dest, u64 x, unsigned width) {
    for (unsigned i = 0; i < width; ++i)
        dest.push_back(static_cast<std::uint8_t>(x >> (i * 8)));
}

inline void append(Bytes& dest, const Bytes& src) {
    dest.insert(dest.end(), src.begin(), src.end());
}

inline void text(Bytes& dest, std::string_view s) {
    fx::put(dest, s.size(), 8);
    dest.insert(dest.end(), s.begin(), s.end());
}

inline Bytes floats(std::initializer_list<float> values) {
    Bytes bytes;
    for (float x : values) fx::put(bytes, std::bit_cast<std::uint32_t>(x), 4);
    return bytes;
}

inline Bytes repeated(float x, std::size_t n, bool bf16 = false) {
    Bytes bytes;
    for (std::size_t i = 0; i < n; ++i) {
        auto bits = std::bit_cast<std::uint32_t>(x);
        fx::put(bytes, bf16 ? bits >> 16 : bits, bf16 ? 2 : 4);
    }
    return bytes;
}

inline Path write(const Path& path, const Bytes& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    if (!bytes.empty())
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
    return path;
}

struct Safe {
    std::string name;
    std::string dtype;
    std::vector<u64> shape;
    Bytes data;
};

inline Bytes json(std::string_view header, const Bytes& data = {}) {
    Bytes bytes;
    fx::text(bytes, header);
    fx::append(bytes, data);
    return bytes;
}

inline Bytes safe(const std::vector<Safe>& items) {
    std::ostringstream header;
    header << "{\"__metadata__\":{\"tag\":\"fixture\"}";
    Bytes data;
    for (const auto& t : items) {
        header << ",\"" << t.name << "\":{\"shape\":[";
        for (std::size_t i = 0; i < t.shape.size(); ++i) {
            if (i) header << ',';
            header << t.shape[i];
        }
        header << "],\"data_offsets\":[" << data.size() << ',' << data.size() + t.data.size()
               << "],\"dtype\":\"" << t.dtype << "\"}";
        fx::append(data, t.data);
    }
    header << "} ";
    return fx::json(header.str(), data);
}

struct GG {
    std::string name;
    unsigned type;
    std::vector<u64> shape;
    Bytes data;
};

inline Bytes gguf(const std::vector<GG>& items, unsigned alignment = 32, bool metadata = false) {
    Bytes header = {'G', 'G', 'U', 'F'};
    fx::put(header, 3, 4);
    fx::put(header, items.size(), 8);
    fx::put(header, metadata ? 3 : 0, 8);
    if (metadata) {
        fx::text(header, "tokens");
        fx::put(header, 9, 4);
        fx::put(header, 8, 4);
        fx::put(header, 2, 8);
        fx::text(header, "first");
        fx::text(header, "second");
        fx::text(header, "numbers");
        fx::put(header, 9, 4);
        fx::put(header, 2, 4);
        fx::put(header, 2, 8);
        fx::put(header, 0x00010002, 4);
        fx::text(header, "general.alignment");
        fx::put(header, 4, 4);
        fx::put(header, alignment, 4);
    }
    Bytes data;
    for (const auto& t : items) {
        fx::text(header, t.name);
        fx::put(header, t.shape.size(), 4);
        for (auto it = t.shape.rbegin(); it != t.shape.rend(); ++it) fx::put(header, *it, 8);
        fx::put(header, t.type, 4);
        while (data.size() % alignment) data.push_back(0);
        fx::put(header, data.size(), 8);
        fx::append(data, t.data);
    }
    while (header.size() % alignment) header.push_back(0);
    fx::append(header, data);
    return header;
}

inline ggdiff::Report diff(const Bytes& left, const Bytes& right, ggdiff::Options options = {}) {
    fx::Temp temp;
    ggdiff::Archive a(fx::write(temp.file("a"), left)), b(fx::write(temp.file("b"), right));
    return ggdiff::compare(a, b, options);
}

inline ggdiff::Metrics metrics(const Bytes& left, const Bytes& right, ggdiff::Sampling sampling = {}) {
    auto report = fx::diff(left, right, {sampling, {}});
    return report.tensors.at(0).metrics.value();
}

inline bool invalid(const Bytes& bytes) {
    fx::Temp temp;
    const auto path = fx::write(temp.file("bad"), bytes);
    return fx::rejected([&] { ggdiff::Archive archive(path); });
}

} // namespace fx

#define CHECK(expr) ::fx::check(static_cast<bool>(expr), #expr, __LINE__)
