// SPDX-License-Identifier: MIT
#include "top64/top64.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace top64 {
namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
constexpr std::uint32_t magic = 0x4c343654; // T64L
constexpr auto crc_offset = TopKLogitArchive::header_bytes - 4;

constexpr auto crc_lut = [] {
    std::array<std::uint32_t, 256> lut{};
    for (std::uint32_t i = 0; i < lut.size(); ++i) {
        auto x = i;
        for (int j = 0; j < 8; ++j) x = (x >> 1) ^ ((x & 1u) ? 0xedb88320u : 0u);
        lut[i] = x;
    }
    return lut;
}();

std::uint32_t checksum(std::span<const std::byte> bytes) noexcept {
    std::uint32_t crc = 0xffffffffu;
    for (auto part : {bytes.first(crc_offset), bytes.subspan(TopKLogitArchive::header_bytes)}) {
        for (auto b : part) crc = (crc >> 8) ^ crc_lut[(crc ^ std::to_integer<unsigned>(b)) & 255u];
    }
    return ~crc;
}

// The header and fixed record sizes are checked once before reading any
// fields of the corresponding region. No native struct layout is serialized.
template<class T>
void put(std::byte*& out, T value) noexcept {
    static_assert(std::is_unsigned_v<T>);
    for (std::size_t i = 0; i < sizeof(T); ++i) *out++ = static_cast<std::byte>((value >> (8*i)) & 255u);
}

template<class T>
T get(const std::byte*& in) noexcept {
    static_assert(std::is_unsigned_v<T>);
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i)
        value |= std::to_integer<std::uint64_t>(*in++) << (8*i);
    return static_cast<T>(value);
}

std::size_t encoded_size(std::uint64_t count) {
    constexpr auto header = TopKLogitArchive::header_bytes;
    constexpr auto stride = TopKLogitArchive::record_bytes;
    if (count > (std::numeric_limits<std::size_t>::max() - header) / stride)
        throw std::invalid_argument("archive size overflow");
    return header + static_cast<std::size_t>(count) * stride;
}

void validate(const TopKRecord& r, std::uint32_t vocab) {
    if (r.target_token_id >= vocab || !std::isfinite(r.target_logit) ||
        !std::isfinite(r.log_sum_exp) || !std::isfinite(r.tail_prob) ||
        r.tail_prob < 0 || r.tail_prob >= 1 || (vocab == k && r.tail_prob != 0))
        throw std::invalid_argument("invalid record metadata");

    bool found = false;
    double rest = 0;
    const double maximum = r.logits.front();
    for (std::size_t i = 0; i < k; ++i) {
        const auto id = r.ids[i];
        const auto value = r.logits[i];
        if (id >= vocab || !std::isfinite(value)) throw std::invalid_argument("invalid top entry");
        if (i != 0) {
            if (value > r.logits[i - 1] || (value == r.logits[i - 1] && id <= r.ids[i - 1]))
                throw std::invalid_argument("invalid top order");
            rest += std::exp(value - maximum);
        }
        if (id == r.target_token_id) {
            if (value != r.target_logit) throw std::invalid_argument("inconsistent target logit");
            found = true;
        }
    }
    auto sorted = r.ids;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::invalid_argument("duplicate top ID");
    if (!found && (r.target_logit > r.logits.back() ||
                   (r.target_logit == r.logits.back() && r.target_token_id < r.ids.back())))
        throw std::invalid_argument("omitted target outranks top entry");

    const double captured = 1.0 - r.tail_prob;
    const double expected = maximum + (std::log1p(rest) - std::log(captured));
    // Recovering the normalizer from a tail close to 1 loses precision.
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const double tolerance = eps * (2 * std::abs(maximum) + 128 / captured);
    if (r.log_sum_exp < maximum || std::abs(expected - r.log_sum_exp) > tolerance)
        throw std::invalid_argument("inconsistent log-sum-exp");
    const double scale = captured / (1.0 + rest);
    const double target_mass = found ? 0 : scale * std::exp(r.target_logit - maximum);
    const auto unknown = vocab - k - (found ? 0u : 1u);
    const double capacity = target_mass + static_cast<double>(unknown) *
                                          (scale * std::exp(r.logits.back() - maximum));
    const double slack = 128 * eps * r.tail_prob / captured
                       + static_cast<double>(vocab) * std::numeric_limits<double>::denorm_min();
    if (target_mass > r.tail_prob + slack || r.tail_prob > capacity + slack)
        throw std::invalid_argument("inconsistent tail mass");
}

} // namespace

std::vector<std::byte> TopKLogitArchive::serialize() const {
    if (vocab_size < k) throw std::invalid_argument("invalid vocabulary size");
    std::vector<std::byte> result(encoded_size(records.size()));
    auto* out = result.data();
    put(out, magic);
    put(out, version);
    put(out, static_cast<std::uint16_t>(k));
    put(out, vocab_size);
    put(out, static_cast<std::uint64_t>(records.size()));
    put(out, model_tag_hash);
    auto* crc = out;
    out += 4;
    for (const auto& r : records) {
        validate(r, vocab_size);
        put(out, r.target_token_id);
        put(out, std::bit_cast<std::uint32_t>(r.target_logit));
        put(out, std::bit_cast<std::uint64_t>(r.log_sum_exp));
        put(out, std::bit_cast<std::uint64_t>(r.tail_prob));
        for (auto id : r.ids) put(out, id);
        for (auto value : r.logits) put(out, std::bit_cast<std::uint32_t>(value));
    }
    put(crc, checksum(result));
    return result;
}

TopKLogitArchive TopKLogitArchive::deserialize(std::span<const std::byte> bytes) {
    if (bytes.size() < header_bytes) throw std::invalid_argument("truncated header");
    const auto* in = bytes.data();
    if (get<std::uint32_t>(in) != magic || get<std::uint16_t>(in) != version ||
        get<std::uint16_t>(in) != k) throw std::invalid_argument("invalid archive signature");
    TopKLogitArchive result;
    result.vocab_size = get<std::uint32_t>(in);
    const auto count = get<std::uint64_t>(in);
    result.model_tag_hash = get<std::uint64_t>(in);
    const auto crc = get<std::uint32_t>(in);
    if (result.vocab_size < k || encoded_size(count) != bytes.size())
        throw std::invalid_argument("invalid archive dimensions");
    if (crc != checksum(bytes)) throw std::invalid_argument("archive CRC mismatch");

    result.records.resize(static_cast<std::size_t>(count));
    for (auto& r : result.records) {
        r.target_token_id = get<std::uint32_t>(in);
        r.target_logit = std::bit_cast<float>(get<std::uint32_t>(in));
        r.log_sum_exp = std::bit_cast<double>(get<std::uint64_t>(in));
        r.tail_prob = std::bit_cast<double>(get<std::uint64_t>(in));
        for (auto& id : r.ids) id = get<std::uint32_t>(in);
        for (auto& value : r.logits) value = std::bit_cast<float>(get<std::uint32_t>(in));
        validate(r, result.vocab_size);
    }
    return result;
}

} // namespace top64
