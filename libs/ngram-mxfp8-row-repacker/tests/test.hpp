#pragma once

#include <mxr/repacker.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <string>
#include <utility>
#include <stdexcept>
#include <vector>

namespace test {
using namespace mxr;
using Data = std::vector<std::byte>;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(\
    "check failed at " __FILE__ ":" + std::to_string(__LINE__) + " " #expr); } while (false)

template<class Error = std::exception, class F>
void fails(F&& f) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected an exception");
}

inline Data pattern(std::size_t size, std::uint32_t seed = 37) {
    Data data(size);
    for (auto& b : data) {
        seed = seed * 1664525u + 1013904223u;
        b = static_cast<std::byte>(seed >> 24);
    }
    return data;
}

inline bool equal(Bytes a, Bytes b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end());
}

struct Memory : Source, Sink {
    Data data;
    mutable std::size_t reads = 0;
    mutable std::uint64_t last_offset = 0;
    mutable std::size_t last_size = 0;
    std::size_t writes = 0;
    std::size_t fail_read = 0;
    std::size_t fail_write = 0;

    explicit Memory(Data contents = {}) : data(std::move(contents)) {}
    std::uint64_t size() const override { return data.size(); }
    void read_at(std::uint64_t offset, Buffer bytes) const override {
        if (++reads == fail_read) throw std::runtime_error("injected read failure");
        if (offset > size() || bytes.size() > size() - offset)
            throw std::runtime_error("mock short read");
        last_offset = offset;
        last_size = bytes.size();
        if (!bytes.empty()) std::memcpy(bytes.data(), data.data() + offset, bytes.size());
    }
    void write_at(std::uint64_t offset, Bytes bytes) override {
        if (++writes == fail_write) throw std::runtime_error("injected write failure");
        if (offset > data.max_size() || bytes.size() > data.max_size() - offset)
            throw std::length_error("mock write overflow");
        if (offset + bytes.size() > size()) resize(offset + bytes.size());
        if (!bytes.empty()) std::memcpy(data.data() + offset, bytes.data(), bytes.size());
    }
    void resize(std::uint64_t bytes) override {
        if (bytes > data.max_size()) throw std::length_error("mock resize overflow");
        data.resize(static_cast<std::size_t>(bytes));
    }
};

void run();
} // namespace test

int main() try {
    test::run();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
