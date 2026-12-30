#pragma once

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace serve_json {

class SchemaError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

inline constexpr unsigned max_depth = 64;
inline constexpr unsigned max_properties = 256;

namespace detail {

struct Program;
struct Runner;
struct MaskData;

using Index = std::uint32_t;
struct Properties {
    std::array<std::uint64_t, max_properties / 64> words{};
    bool operator==(const Properties&) const = default;
    void add(Index i) noexcept { words[i / 64] |= std::uint64_t{1} << (i % 64); }
    bool has(Index i) const noexcept { return (words[i / 64] >> (i % 64)) & 1; }
    bool covers(const Properties& other) const noexcept {
        for (std::size_t i = 0; i < words.size(); ++i)
            if (other.words[i] & ~words[i]) return false;
        return true;
    }
};

struct Frame {
    Index node{};
    bool object{};
    Properties seen{};
    bool operator==(const Frame&) const = default;
};

struct Decoder {
    enum Mode : unsigned char { plain, escaped, hex, slash, u, low, utf8 } mode{};
    unsigned char left{};
    Index part{}, base{};
    bool operator==(const Decoder&) const = default;
    Index read(unsigned char byte) noexcept;
};

struct Number {
    enum Phase : unsigned char {
        initial, minus, zero, digits, point, fraction, exponent, sign, power
    } phase{};
    bool nonzero{}, negative_power{};
    std::uint64_t places{}, last_fraction{}, trailing{}, magnitude{};
    bool operator==(const Number&) const = default;
    bool read(unsigned char byte, bool integer) noexcept;
    bool complete(bool integer) const noexcept;
};

enum class Phase : unsigned char {
    value, first_item, first_key, key, colon, after, done,
    name, text, literal, number
};

struct Cursor {
    Phase phase{};
    Index node{}, row{};
    Decoder decoder{};
    Number number{};
    bool operator==(const Cursor&) const = default;
};
} // namespace detail

// A value snapshot. Copies are independent and share no mutable storage.
class State {
    friend class Dfa;
    friend struct detail::Runner;
    friend struct detail::MaskData;
    std::uint64_t owner_{};
    detail::Cursor cursor_{};
    unsigned depth_{};
    std::array<detail::Frame, max_depth> frames_{};
public:
    State() = default; // Unbound until assigned a start state.
};

class Dfa {
    friend class TokenMaskEngine;
    std::shared_ptr<const detail::Program> program_;
    explicit Dfa(std::shared_ptr<const detail::Program> program);
public:
    static Dfa compile(std::string_view schema);
    [[nodiscard]] State start() const noexcept;
    [[nodiscard]] bool accepting(const State& state) const noexcept;
    [[nodiscard]] bool accepts(std::string_view json) const noexcept;
    [[nodiscard]] std::bitset<256> next_bytes(const State& state) const noexcept;

    // On failure, the entire snapshot is unchanged.
    [[nodiscard]] bool advance(State& state, std::string_view bytes) const noexcept;
    [[nodiscard]] bool advance_byte(State& state, unsigned char byte) const noexcept;
};

} // namespace serve_json
