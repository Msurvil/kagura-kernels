#include "mxfp4/manifest.hpp"

#include <algorithm>
#include <charconv>
#include <stdexcept>

namespace mxfp4 {
namespace {

constexpr std::string_view header = "layer,expert_id,tier";

[[noreturn]] void malformed() {
    throw std::invalid_argument("invalid MXFP4 manifest");
}

void canonicalize(std::vector<ExpertKey>& keys) {
    std::sort(keys.begin(), keys.end());
    if (std::adjacent_find(keys.begin(), keys.end()) != keys.end()) {
        throw std::invalid_argument("duplicate manifest key");
    }
}

void append_id(std::string& out, std::uint32_t value) {
    char buf[10];
    const auto result = std::to_chars(buf, buf + sizeof(buf), value);
    out.append(buf, result.ptr);
}

class Reader {
    std::string_view rest_;
    bool json_;

    void space() {
        if (json_) {
            while (!rest_.empty() && std::string_view(" \t\r\n").find(rest_.front()) !=
                                      std::string_view::npos) {
                rest_.remove_prefix(1);
            }
        }
    }
    bool take(std::string_view token) {
        space();
        if (!rest_.starts_with(token)) return false;
        rest_.remove_prefix(token.size());
        return true;
    }
    void require(std::string_view token) {
        if (!take(token)) malformed();
    }
    std::uint32_t id() {
        space();
        if (rest_.empty()) malformed();
        std::uint32_t value = 0;
        const auto first = rest_.data();
        const auto [end, ec] = std::from_chars(first, first + rest_.size(), value);
        if (ec != std::errc{} || (end - first > 1 && *first == '0')) malformed();
        rest_.remove_prefix(static_cast<std::size_t>(end - first));
        return value;
    }
    ExpertKey json_record() {
        ExpertKey key{};
        unsigned seen = 0;
        require("{");
        do {
            unsigned field;
            if (take("\"layer\"")) field = 1;
            else if (take("\"expert_id\"")) field = 2;
            else if (take("\"tier\"")) field = 4;
            else malformed();
            if (seen & field) malformed();
            seen |= field;
            require(":");
            if (field == 1) key.layer = id();
            else if (field == 2) key.expert_id = id();
            else require("\"MXFP4\"");
        } while (take(","));
        require("}");
        if (seen != 7) malformed();
        return key;
    }

public:
    Reader(std::string_view text, bool json) : rest_(text), json_(json) {}

    std::vector<ExpertKey> read() {
        std::vector<ExpertKey> keys;
        if (json_) {
            require("[");
            if (!take("]")) {
                do {
                    keys.push_back(json_record());
                } while (take(","));
                require("]");
            }
            space();
            if (!rest_.empty()) malformed();
        } else {
            require(header);
            while (!rest_.empty()) {
                if (!take("\r\n")) require("\n");
                if (rest_.empty()) break;
                const auto layer = id();
                require(",");
                const auto expert = id();
                require(",MXFP4");
                keys.push_back({layer, expert});
            }
        }
        canonicalize(keys);
        return keys;
    }
};

bool is_json(Format format) {
    if (format != Format::json && format != Format::csv) malformed();
    return format == Format::json;
}

} // namespace

std::string export_manifest(std::span<const ExpertKey> promoted, Format format) {
    const bool json = is_json(format);
    std::vector<ExpertKey> keys(promoted.begin(), promoted.end());
    canonicalize(keys);
    std::string out;
    if (json) out += '[';
    else {
        out += header;
        out += '\n';
    }
    for (const auto& key : keys) {
        if (json) {
            if (out.size() > 1) out += ',';
            out += "{\"layer\":";
        }
        append_id(out, key.layer);
        out += json ? ",\"expert_id\":" : ",";
        append_id(out, key.expert_id);
        out += json ? ",\"tier\":\"MXFP4\"}" : ",MXFP4\n";
    }
    if (json) out += ']';
    return out;
}

std::vector<ExpertKey> import_manifest(std::string_view text, Format format) {
    return Reader(text, is_json(format)).read();
}

} // namespace mxfp4
