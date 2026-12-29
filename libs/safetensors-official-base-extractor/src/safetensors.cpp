#include "safetensors.hpp"

#include <algorithm>
#include <limits>
#include <regex>
#include <stdexcept>
#include <tuple>

namespace base_extractor::detail {
namespace {
using Size = std::uint64_t;
constexpr Size max_header = 100'000'000;

bool glob(std::string_view text, std::string_view pattern) {
    std::size_t pos = 0, at = 0, star = pattern.npos, retry = 0;
    while (pos < text.size()) {
        if (at < pattern.size() && pattern[at] == '*') {
            star = at++;
            retry = pos;
        } else if (at < pattern.size() && (pattern[at] == '?' || text[pos] == pattern[at])) {
            ++pos;
            ++at;
        } else if (star != pattern.npos) {
            at = star + 1;
            pos = ++retry;
        } else {
            return false;
        }
    }
    while (at < pattern.size() && pattern[at] == '*') ++at;
    return at == pattern.size();
}

struct Matcher {
    const Patterns& patterns;
    std::vector<std::regex> expressions;

    explicit Matcher(const Patterns& p) : patterns(p) {
        for (const auto& re : p.regexes) expressions.emplace_back(re);
    }
    bool empty() const {
        return patterns.prefixes.empty() && patterns.globs.empty() && expressions.empty();
    }
    bool matches(const std::string& name) const {
        for (auto& p : patterns.prefixes) if (name.starts_with(p)) return true;
        for (auto& p : patterns.globs) if (glob(name, p)) return true;
        for (auto& re : expressions) if (std::regex_match(name, re)) return true;
        return false;
    }
};

// Require a single portable filename. Avoid case aliases, drive-relative paths,
// device names and NTFS alternate streams even when generating on Linux.
std::string checked_name(const std::string& file) {
    if (!file.ends_with(".safetensors") || file.size() <= 12 ||
        file.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-") != file.npos) {
        throw std::runtime_error("invalid shard filename: " + file);
    }
    std::string lower = file;
    for (char& ch : lower) if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
    const auto stem = lower.substr(0, lower.find('.'));
    if (stem == "con" || stem == "prn" || stem == "aux" || stem == "nul" ||
        (stem.size() == 4 && (stem.starts_with("com") || stem.starts_with("lpt")) &&
         stem.back() >= '0' && stem.back() <= '9')) throw std::runtime_error("reserved filename: " + file);
    return lower;
}

Size width(const std::string& dtype) {
    if (dtype == "F8_E4M3" || dtype == "F8_E8M0" || dtype == "I8" || dtype == "U8") return 1;
    if (dtype == "BF16" || dtype == "F16") return 2;
    if (dtype == "F32" || dtype == "I32") return 4;
    if (dtype == "I64") return 8;
    throw std::runtime_error("unsupported dtype: " + dtype);
}

Size tensor_size(const Json& tensor) {
    Size bytes = width(tensor.at("dtype").str());
    for (const Json& dim : tensor.at("shape").array()) {
        const auto n = dim.u64();
        if (n && bytes > std::numeric_limits<Size>::max() / n) {
            throw std::runtime_error("tensor shape overflows byte count");
        }
        bytes *= n;
    }
    return bytes;
}

std::string encode_header(const Json& header) {
    std::string result(8, '\0');
    result += header.dump();
    while (result.size() % 8) result += ' ';
    const Size n = result.size() - 8;
    if (n > max_header) throw std::runtime_error("repacked header too large");
    for (unsigned i = 0; i < 8; ++i) result[i] = static_cast<char>((n >> (8 * i)) & 255);
    return result;
}

} // namespace

Json read_json(const fs::path& file) {
    const auto length = fs::file_size(file);
    auto input = open_input(file);
    return Json::parse(input, length);
}

Index read_index(const fs::path& directory, const Options& options) {
    Index index;
    index.document = read_json(directory / index_name);
    const auto& weights = index.document.at("weight_map").object();
    index.document["metadata"].object();
    Matcher include(options.include), exclude(options.exclude);
    std::set<std::string> filenames;
    for (const auto& [name, value] : weights) {
        const auto& file = value.str();
        if (name == "__metadata__") throw std::runtime_error("reserved tensor name");
        if (++index.counts[file] == 1 && !filenames.insert(checked_name(file)).second) {
            throw std::runtime_error("case-insensitive shard filename collision");
        }
        if ((!include.empty() && !include.matches(name)) || exclude.matches(name)) {
            index.excluded.insert(name);
        }
    }
    return index;
}

Shard read_shard(std::istream& input, Size size, const std::string& file, const Index& index) {
    if (size < 8 || size > std::numeric_limits<Size>::max() / 8) {
        throw std::runtime_error("invalid shard size");
    }
    char prefix[8];
    read_exact(input, prefix, 8);
    Size length = 0;
    for (int i = 0; i < 8; ++i) length |= Size{static_cast<unsigned char>(prefix[i])} << (i * 8);
    if (length > max_header || length > size - 8 || !length || input.peek() != '{') {
        throw std::runtime_error("invalid Safetensors header");
    }
    auto header = Json::parse(input, length);
    Shard shard{};
    shard.data_offset = length + 8;
    const Size payload_size = size - shard.data_offset;
    const auto& weights = index.document.at("weight_map").object();
    for (const auto& [name, entry] : header.object()) {
        if (name == "__metadata__") {
            for (const auto& pair : entry.object()) pair.second.str();
            continue;
        }
        const auto it = weights.find(name);
        if (it == weights.end() || it->second.str() != file) {
            throw std::runtime_error("unindexed or misplaced tensor: " + name);
        }
        const auto& offsets = entry.at("data_offsets").array();
        if (offsets.size() != 2) throw std::runtime_error("expected two data offsets");
        const Size begin = offsets[0].u64(), end = offsets[1].u64();
        if (begin > end || end > payload_size || end - begin != tensor_size(entry)) {
            throw std::runtime_error("invalid size or offsets for " + name);
        }
        shard.tensors.push_back({name, begin, end});
    }
    const auto count = index.counts.at(file);
    if (shard.tensors.size() != count) throw std::runtime_error("missing indexed tensor");
    std::sort(shard.tensors.begin(), shard.tensors.end(), [](const Tensor& a, const Tensor& b) {
        return std::tie(a.start, a.end, a.name) < std::tie(b.start, b.end, b.name);
    });
    Size cursor = 0;
    for (const auto& tensor : shard.tensors) {
        if (tensor.start != cursor) throw std::runtime_error("noncontiguous tensor offsets");
        cursor = tensor.end;
    }
    if (cursor != payload_size) throw std::runtime_error("unreferenced shard data");

    // All source ranges (including discarded ones) are valid and disjoint.
    // The retained byte sum therefore cannot exceed the source payload size.
    std::erase_if(shard.tensors, [&](const Tensor& tensor) {
        if (!index.excluded.contains(tensor.name)) return false;
        header.object().erase(tensor.name);
        return true;
    });
    const bool repack = shard.tensors.size() != count;
    for (const auto& tensor : shard.tensors) {
        const auto start = shard.payload;
        shard.payload += tensor.end - tensor.start;
        if (repack) header[tensor.name]["data_offsets"] = Json::Array{start, shard.payload};
    }
    if (repack && !shard.tensors.empty()) shard.prefix = encode_header(header);
    if (shard.size() > std::numeric_limits<Size>::max() / 8) {
        throw std::runtime_error("output exceeds SHA-256 size limit");
    }
    return shard;
}
} // namespace base_extractor::detail
