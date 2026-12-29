#pragma once

#include "tdml/sha256.hpp"

namespace tdml::detail {

// Domain bytes distinguish the four kinds of hash input in format version 1.
enum class Domain : std::uint8_t { Leaf = 0, Branch = 1, Root = 2, Manifest = 3 };

class HashWriter {
public:
    explicit HashWriter(Domain domain) {
        const auto tag = static_cast<std::byte>(domain);
        hash_.update(std::span{&tag, 1});
    }

    void number(std::uint64_t value) {
        std::array<std::byte, 8> encoded;
        for (unsigned i = 0; i < 8; ++i) {
            encoded[7 - i] = static_cast<std::byte>(value >> (8 * i));
        }
        hash_.update(encoded);
    }

    void text(std::string_view value) {
        number(value.size());
        hash_.update(value);
    }

    void digest(const Digest& value) { hash_.update(std::as_bytes(std::span{value})); }
    [[nodiscard]] Digest finish() const noexcept { return hash_.digest(); }

private:
    Sha256 hash_;
};

} // namespace tdml::detail
