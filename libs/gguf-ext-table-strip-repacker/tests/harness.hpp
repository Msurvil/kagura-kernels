#pragma once

#include "gguf/repack.hpp"

#include <cstring>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("failed: " #expr); } while (false)

namespace test {

template<class F>
void rejects(F&& f) {
    try {
        f();
    } catch (const gguf::Error&) {
        return;
    }
    throw std::runtime_error("expected gguf::Error");
}

struct Memory : gguf::Input, gguf::Output {
    std::vector<std::byte> data;

    std::uint64_t size() const override { return data.size(); }
    void read_at(std::uint64_t offset, std::span<std::byte> dst) const override {
        CHECK(offset <= size() && dst.size() <= size() - offset);
        if (!dst.empty()) std::memcpy(dst.data(), data.data() + offset, dst.size());
    }
    void write(std::span<const std::byte> src) override {
        data.insert(data.end(), src.begin(), src.end());
    }
    std::span<const std::byte> view(gguf::Region region) const {
        CHECK(region.offset <= size() && region.size <= size() - region.offset);
        return std::span(data).subspan(static_cast<std::size_t>(region.offset),
                                      static_cast<std::size_t>(region.size));
    }
    std::string_view text(gguf::Region region) const {
        const auto bytes = view(region);
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }
    void patch(std::size_t pos, std::uint64_t value, unsigned width) {
        CHECK(pos + width <= data.size());
        for (unsigned i = 0; i < width; ++i) {
            data[pos + i] = static_cast<std::byte>(value & 255);
            value >>= 8;
        }
    }
};

inline void alignment(gguf::Encoder& out, std::uint32_t value) {
    out.key("general.alignment", gguf::Type::u32);
    out.scalar(value);
}

// Three disjoint tensors in nonphysical table order with nonzero input gaps.
// The last tensor ends exactly at EOF without any trailing padding.
inline Memory sample(std::endian order = std::endian::little, std::uint32_t explicit_align = 0) {
    using namespace gguf;
    Memory file;
    Encoder out(file, order);
    const auto unit = explicit_align ? explicit_align : default_alignment;
    out.header(3, explicit_align ? 3 : 2);
    out.key("tokenizer.label", Type::string);
    out.string(std::string_view("x\0y", 3));
    if (explicit_align) alignment(out, explicit_align);
    out.key("app.scores", Type::array);
    out.array(Type::f32, 2);
    out.scalar<std::uint32_t>(0x7fc00034);
    out.scalar<std::uint32_t>(0x80000000);
    out.tensor(Tensor("head", std::array<std::uint64_t, 2>{3, 5}, 1, 7 * unit));
    out.tensor(Tensor("ext.embed", std::array<std::uint64_t, 2>{32, 4}, 2, unit));
    out.tensor(Tensor("tail", std::array<std::uint64_t, 1>{19}, 24, 0));
    out.pad_to(unit);
    for (std::uint32_t i = 0; i < 7 * unit + 30; ++i)
        out.scalar(static_cast<std::uint8_t>((i * 137 + 11) % 256));
    return file;
}

} // namespace test
