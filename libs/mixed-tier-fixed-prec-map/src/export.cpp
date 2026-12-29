#include <fpm/fixed_precision_map.hpp>

#include <charconv>

namespace fpm {
namespace {

void number(std::string& out, std::uint64_t value) {
    char digits[20];
    const auto end = std::to_chars(digits, digits + sizeof(digits), value).ptr;
    out.append(digits, end);
}

void append_values(std::string& out, const FixedPrecisionMap& map, std::uint32_t layer,
                   char separator) {
    for (std::uint32_t id = 0; id < map.num_experts(); ++id) {
        if (id != 0) {
            out += separator;
        }
        number(out, map.lookup(layer, id));
    }
}

} // namespace

std::string FixedPrecisionMap::fingerprint_hex() const {
    constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(digest_.size() * 2);
    for (const auto byte : digest_) {
        out += hex[byte >> 4];
        out += hex[byte & 15];
    }
    return out;
}

std::string FixedPrecisionMap::to_json() const {
    std::string out = "{\"num_layers\":";
    number(out, layers_);
    out += ",\"num_experts\":";
    number(out, experts_);
    out += ",\"num_tiers\":";
    number(out, tiers_);
    out += ",\"tier_bytes\":[";
    for (std::size_t i = 0; i < tiers_; ++i) {
        if (i != 0) {
            out += ',';
        }
        number(out, costs_[i]);
    }
    out += "],\"tiers\":[";
    for (std::uint32_t layer = 0; layer < layers_; ++layer) {
        if (layer != 0) {
            out += ',';
        }
        out += '[';
        append_values(out, *this, layer, ',');
        out += ']';
    }
    out += "]}";
    return out;
}

std::string FixedPrecisionMap::to_text() const {
    std::string out = "FPM1 ";
    number(out, layers_);
    out += ' ';
    number(out, experts_);
    out += ' ';
    number(out, tiers_);
    out += "\ntier_bytes";
    for (const auto cost : tier_bytes()) {
        out += ' ';
        number(out, cost);
    }
    out += '\n';
    for (std::uint32_t layer = 0; layer < layers_; ++layer) {
        out += "layer ";
        number(out, layer);
        out += ' ';
        append_values(out, *this, layer, ' ');
        out += '\n';
    }
    return out;
}

} // namespace fpm
