#pragma once

#include "dedup_chk/verify.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace test {
using namespace dedup_chk;
using Bytes = std::vector<std::byte>;
using Path = std::filesystem::path;

inline void check(bool condition, const char* expr, int line) {
    if (!condition) {
        throw std::runtime_error("failed at line " + std::to_string(line) + " - " + expr);
    }
}

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __LINE__)

template<class Error = std::runtime_error, class F>
void rejects(F&& f) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected exception");
}

inline std::span<const std::byte> view(std::string_view text) {
    return std::as_bytes(std::span(text));
}

inline Bytes bytes(std::string_view text) {
    return Bytes(view(text).begin(), view(text).end());
}

inline Bytes ramp(std::size_t length) {
    Bytes data(length);
    for (std::size_t i = 0; i < length; ++i) {
        data[i] = static_cast<std::byte>(i & 255);
    }
    return data;
}

inline std::string hex(const Sha256::Digest& digest) {
    std::string result;
    constexpr char digits[] = "0123456789abcdef";
    for (const auto b : digest) {
        const auto v = std::to_integer<unsigned>(b);
        result += digits[v >> 4];
        result += digits[v & 15];
    }
    return result;
}

class Files {
public:
    Files() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int i = 0; i < 100; ++i) {
            root_ = std::filesystem::temp_directory_path()
                  / ("dedup-chk-test-" + std::to_string(stamp) + "-" + std::to_string(i));
            if (std::filesystem::create_directory(root_)) {
                return;
            }
        }
        throw std::runtime_error("no temporary directory available");
    }
    Files(const Files&) = delete;
    Files& operator=(const Files&) = delete;
    ~Files() {
        std::error_code ec;
        std::filesystem::remove_all(root_, ec);
    }

    Path write(const Bytes& data) {
        const auto file = root_ / std::to_string(next_++);
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(file, std::ios::binary);
        if (!data.empty()) {
            out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        }
        out.close();
        return file;
    }

    void invalid(const Bytes& data) {
        const auto path = write(data);
        rejects([&] { Archive archive(path); });
    }

private:
    Path root_;
    unsigned next_ = 0;
};

inline void patch(Bytes& data, std::size_t pos, std::uint64_t n, std::size_t width = 8) {
    for (std::size_t i = 0; i < width; ++i) {
        data.at(pos + i) = static_cast<std::byte>(n & 255);
        n >>= 8;
    }
}

inline void number(Bytes& data, std::uint64_t n, std::size_t width = 8) {
    const auto pos = data.size();
    data.resize(pos + width);
    patch(data, pos, n, width);
}

inline void string_field(Bytes& data, std::string_view text) {
    number(data, text.size());
    for (const auto b : view(text)) {
        data.push_back(b);
    }
}

struct Entry {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::uint32_t dtype;
    Bytes data;
};

inline void descriptor(Bytes& data, const Entry& e) {
    string_field(data, e.name);
    number(data, e.shape.size(), 4);
    for (auto d : e.shape) {
        number(data, d);
    }
    number(data, e.dtype, 4);
}

inline Bytes manifest(const std::vector<Entry>& entries, std::size_t gap = 0) {
    auto file = bytes("TDMF");
    number(file, 1, 4);
    number(file, entries.size());
    std::vector<std::size_t> patches;
    for (const auto& e : entries) {
        descriptor(file, e);
        patches.push_back(file.size());
        number(file, 0);
        number(file, e.data.size());
    }
    file.resize(file.size() + gap, std::byte{0x5a});
    for (std::size_t i = 0; i < entries.size(); ++i) {
        patch(file, patches[i], file.size());
        const auto& raw = entries[i].data;
        file.insert(file.end(), raw.begin(), raw.end());
    }
    return file;
}

inline Bytes gguf(const std::vector<Entry>& entries, std::uint64_t attributes = 0,
                  const Bytes& kv = {}, std::size_t alignment = 32) {
    auto file = bytes("GGUF");
    number(file, 3, 4);
    number(file, entries.size());
    number(file, attributes);
    file.insert(file.end(), kv.begin(), kv.end());
    Bytes payload;
    const auto pad = [alignment](Bytes& data) {
        while (data.size() % alignment != 0) {
            data.push_back(std::byte{0xaa});
        }
    };
    for (const auto& e : entries) {
        descriptor(file, e);
        pad(payload);
        number(file, payload.size());
        payload.insert(payload.end(), e.data.begin(), e.data.end());
    }
    pad(file);
    file.insert(file.end(), payload.begin(), payload.end());
    return file;
}

struct Events final : Sink {
    std::vector<Reference> refs;
    std::vector<Difference> diffs;
    void shared(const Reference& ref) override { refs.push_back(ref); }
    void different(const Difference& diff) override { diffs.push_back(diff); }
};

} // namespace test
