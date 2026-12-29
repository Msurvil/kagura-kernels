#pragma once

#include "io.hpp"
#include "json.hpp"

#include <base_extractor/extractor.hpp>
#include <set>

namespace base_extractor::detail {

inline constexpr char index_name[] = "model.safetensors.index.json";
inline constexpr char manifest_name[] = "manifest.sha256.json";

struct Index {
    Json document;
    std::map<std::string, std::size_t> counts;
    std::set<std::string> excluded;
};

struct Tensor {
    std::string name;
    std::uint64_t start, end;
};

struct Shard {
    std::uint64_t data_offset;
    std::vector<Tensor> tensors;
    std::uint64_t payload = 0;
    std::string prefix; // Only for repacked shards, includes the length field.

    std::uint64_t size() const {
        return (prefix.empty() ? data_offset : prefix.size()) + payload;
    }
};

Json read_json(const fs::path& file);
Index read_index(const fs::path& directory, const Options& options);
Shard read_shard(std::istream& input, std::uint64_t size, const std::string& file, const Index& index);

} // namespace base_extractor::detail
