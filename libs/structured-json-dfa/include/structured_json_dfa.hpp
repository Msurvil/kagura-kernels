// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace structured_json_dfa {

inline constexpr std::size_t max_depth = 32;
inline constexpr std::size_t max_properties = 64;
inline constexpr std::size_t max_token_bytes = 512;

namespace detail {
struct Program;
struct Machine;
enum class Phase : std::uint8_t;
enum class Encoding : std::uint8_t;
struct Decoder {
    std::uint32_t partial;
    std::uint16_t high;
    std::uint8_t remaining;
    Encoding encoding;
};
} // namespace detail

// Snapshots borrow their compiled program. Keep the owning Schema alive.
class ConstraintState {
public:
    ConstraintState(const ConstraintState&) = default;
    ConstraintState& operator=(const ConstraintState&) = default;

private:
    friend class Schema;
    friend class TokenMasker;
    friend struct detail::Machine;
    ConstraintState() = default;

    const detail::Program* program_;
    // A frame is either a seen-key bitset or the number of completed items.
    std::uint64_t frames_[max_depth];
    std::uint64_t length_;
    detail::Decoder decoder_;
    std::uint32_t node_;
    std::uint32_t match_;
    detail::Phase phase_;
    std::uint8_t depth_;
    std::uint8_t literal_pos_;
};
static_assert(std::is_trivially_copyable_v<ConstraintState>);

class Schema {
public:
    // Throws std::invalid_argument for malformed or unsupported schemas.
    [[nodiscard]] static Schema compile(std::string_view json);
    [[nodiscard]] ConstraintState initial_state() const noexcept;
    Schema(Schema&&) noexcept;
    Schema& operator=(Schema&&) noexcept;
    ~Schema();

private:
    explicit Schema(std::unique_ptr<const detail::Program>);
    std::unique_ptr<const detail::Program> program_;
};

[[nodiscard]] std::optional<ConstraintState>
advance_byte(const ConstraintState& state, std::uint8_t byte) noexcept;

// Transactional. On failure the original snapshot is unchanged.
[[nodiscard]] bool consume(ConstraintState& state, std::string_view bytes) noexcept;
// A token may end inside any valid prefix, including a partial UTF-8 scalar.
[[nodiscard]] bool allows_token(const ConstraintState& state, std::string_view bytes) noexcept;
[[nodiscard]] bool is_complete(const ConstraintState& state) noexcept;

class TokenMasker {
public:
    explicit TokenMasker(std::span<const std::string_view> tokens);
    explicit TokenMasker(std::span<const std::string> tokens);
    TokenMasker(TokenMasker&&) noexcept;
    TokenMasker& operator=(TokenMasker&&) noexcept;
    ~TokenMasker();

    [[nodiscard]] std::size_t word_count() const noexcept;
    // Overwrite word_count() words. Bit (id % 64) of word (id / 64)
    // denotes token id. An undersized output returns false without writing.
    [[nodiscard]] bool fill_mask(const ConstraintState& state,
                                 std::span<std::uint64_t> out) const noexcept;

private:
    struct Trie;
    std::unique_ptr<const Trie> trie_;
};

} // namespace structured_json_dfa
