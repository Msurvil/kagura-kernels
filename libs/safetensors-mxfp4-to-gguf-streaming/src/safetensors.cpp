#include "internal.hpp"
#include "json.hpp"

#include <algorithm>
#include <map>
#include <tuple>

namespace mxpack::detail {
namespace {

struct Tensor {
    std::string dtype;
    std::vector<u64> shape;
    u64 begin = 0, end = 0;
    std::size_t file = 0;
    u64 size() const { return end - begin; }
};

using Tensors = std::map<std::string, Tensor, std::less<>>;
using WeightMap = std::map<std::string, std::size_t, std::less<>>;

std::string read_text(std::istream& f, u64 n) {
    require(n && n <= max_header, "invalid header or index length (64 MiB maximum)");
    std::string text(n, '\0');
    read_all(f, std::as_writable_bytes(std::span(text)));
    return text;
}

void add_shard(Plan& plan, const fs::path& path) {
    require(plan.shards.size() < max_shards, "too many shards");
    plan.shards.push_back({path, file_bytes(path), fs::last_write_time(path)});
}

void parse_index(const fs::path& path, Plan& plan, WeightMap& index) {
    std::ifstream f(path, std::ios::binary);
    auto text = read_text(f, file_bytes(path));
    Json json(text);
    std::map<std::string, std::size_t> files;
    bool found = false;
    json.object([&](const std::string& key) {
        if (key != "weight_map") return json.skip();
        require(!found, "duplicate weight_map");
        found = true;
        json.object([&](const std::string& name) {
            auto filename = json.string();
            auto relative = fs::path(filename);
            require(!relative.empty() && !relative.has_root_path() &&
                    filename.find('\\') == std::string::npos &&
                    std::find(relative.begin(), relative.end(), "..") == relative.end(),
                    "expected a relative shard filename without traversal");
            auto [it, fresh] = files.emplace(filename, files.size());
            if (fresh) add_shard(plan, path.parent_path() / relative);
            require(index.size() < max_entries && index.emplace(name, it->second).second,
                    "duplicate weight_map entry or index too large");
        });
    });
    json.finish();
    require(found && !index.empty(), "empty or missing weight_map");
}

bool byte_storage(std::string_view d) { return d == "U8" || d == "I8"; }

bool scale_dtype(std::string_view d) {
    return byte_storage(d) || d == "F8_E8M0" || d == "F8_E8M0FNU" || d == "E8M0";
}

bool float8(std::string_view d) {
    return d == "F8_E4M3" || d == "F8_E4M3FN" || d == "F8_E5M2" ||
           d == "F8_E4M3FNUZ" || d == "F8_E5M2FNUZ";
}

u64 tensor_bytes(std::string_view d, u64 count) {
    if (d == "F4" || d == "I4" || d == "U4") {
        require(count % 2 == 0, "partial nibble byte");
        return count / 2;
    }
    if (d == "BOOL" || scale_dtype(d) || float8(d)) return count;
    if (d == "U16" || d == "I16" || d == "F16" || d == "BF16") return mul(count, 2);
    if (d == "U32" || d == "I32" || d == "F32") return mul(count, 4);
    if (d == "U64" || d == "I64" || d == "F64" || d == "C64") return mul(count, 8);
    throw std::runtime_error("unsupported Safetensors dtype");
}

Tensor parse_tensor(Json& json, std::size_t file, u64 data_start, u64 file_size) {
    Tensor t;
    t.file = file;
    bool shape = false, offsets = false;
    u64 elements = 1;
    json.object([&](const std::string& key) {
        if (key == "dtype") {
            require(t.dtype.empty(), "duplicate dtype");
            t.dtype = json.string(24);
            require(!t.dtype.empty(), "empty dtype");
        } else if (key == "shape") {
            require(!shape, "duplicate shape");
            shape = true;
            json.array([&] {
                require(t.shape.size() < 8, "tensor rank exceeds 8");
                t.shape.push_back(json.integer());
                elements = mul(elements, t.shape.back());
            });
        } else if (key == "data_offsets") {
            require(!offsets, "duplicate data_offsets");
            offsets = true;
            unsigned n = 0;
            json.array([&] {
                require(n < 2, "too many offsets");
                (n++ == 0 ? t.begin : t.end) = add(data_start, json.integer());
            });
            require(n == 2 && t.begin <= t.end && t.end <= file_size, "invalid tensor extent");
        } else {
            throw std::runtime_error("unknown tensor field");
        }
    });
    require(shape && offsets && !t.dtype.empty(), "incomplete tensor descriptor");
    require(t.size() == tensor_bytes(t.dtype, elements), "shape does not match byte count");
    return t;
}

void parse_shard(const Shard& shard, std::size_t file, const WeightMap& index,
                 Tensors& tensors, Crc& fingerprint, u64& text_bytes) {
    std::ifstream f(shard.path, std::ios::binary);
    std::array<std::byte, 8> prefix;
    read_all(f, prefix);
    u64 length = decode<u64>(prefix.data());
    u64 start = add(8, length);
    require(start <= shard.size, "truncated Safetensors header");
    auto text = read_text(f, length);
    require(text.front() == '{', "invalid Safetensors header");
    fingerprint.text(shard.path.generic_string());
    fingerprint.number(shard.size);
    fingerprint.number(static_cast<u64>(shard.mtime.time_since_epoch().count()));
    fingerprint.text(text);

    Json json(text);
    bool metadata = false;
    std::vector<std::pair<u64, u64>> extents;
    json.object([&](const std::string& name) {
        if (name == "__metadata__") {
            require(!metadata, "duplicate __metadata__");
            metadata = true;
            json.object([&](const auto&) { json.string(1 << 20); });
            return;
        }
        if (!index.empty()) {
            auto it = index.find(name);
            require(it != index.end() && it->second == file, "shard disagrees with weight_map");
        }
        text_bytes = add(text_bytes, name.size());
        require(!name.empty() && text_bytes <= max_text && tensors.size() < max_entries,
                "tensor name or descriptor limit exceeded");
        auto tensor = parse_tensor(json, file, start, shard.size);
        extents.emplace_back(tensor.begin, tensor.end);
        require(tensors.emplace(name, std::move(tensor)).second, "duplicate tensor");
    });
    json.finish();
    std::sort(extents.begin(), extents.end());
    u64 cursor = start;
    for (auto [begin, end] : extents) {
        require(begin == cursor, "tensor data has a hole or overlap");
        cursor = end;
    }
    require(cursor == shard.size, "unindexed Safetensors bytes");
}

struct Ids {
    u32 layer = shared, expert = shared;
    bool stacked = false;
};

bool parse_id(std::string_view id, u32& out) {
    if (id.empty() || id.front() < '0' || id.front() > '9') return false;
    u32 value = 0;
    auto end = id.data() + id.size();
    auto r = std::from_chars(id.data(), end, value);
    require(r.ec == std::errc{} && r.ptr == end && value != shared, "invalid layer or expert id");
    require(out == shared, "ambiguous layer or expert id");
    out = value;
    return true;
}

Ids identify(std::string_view name) {
    Ids ids;
    std::string_view previous;
    while (!name.empty()) {
        auto dot = name.find('.');
        auto part = name.substr(0, dot);
        if (previous == "layers" || previous == "layer") parse_id(part, ids.layer);
        if (previous == "experts" || previous == "expert") {
            if (!parse_id(part, ids.expert)) ids.stacked = true;
        }
        if (part.starts_with("layer_")) parse_id(part.substr(6), ids.layer);
        if (part.starts_with("expert_")) parse_id(part.substr(7), ids.expert);
        previous = part;
        if (dot == name.npos) break;
        name.remove_prefix(dot + 1);
    }
    return ids;
}

using Ranks = std::map<u32, std::size_t>;
Ranks ranks(const std::vector<u32>& ids) {
    require(ids.size() <= max_entries, "too many requested IDs");
    Ranks result;
    for (auto id : ids)
        require(id != shared && result.emplace(id, result.size()).second, "duplicate or reserved ID");
    return result;
}

std::pair<std::size_t, u32> priority(const Ranks& order, u32 id) {
    auto it = order.find(id);
    return {it == order.end() ? order.size() : it->second, id};
}

void validate_shape(const Tensor& w, const Tensor& s, u32 width) {
    require(s.size() && !w.shape.empty() && w.size() == mul(s.size(), width),
            "expected 32 MX values per scale");
    // Flat scales, a reduced last dimension, or an explicit final block dimension.
    if (s.shape.size() <= 1) return;
    auto units = w.dtype == "F4" ? 32 : width;
    bool reduced = w.shape.size() == s.shape.size() &&
                   std::equal(s.shape.begin(), s.shape.end() - 1, w.shape.begin()) &&
                   w.shape.back() == mul(s.shape.back(), units);
    bool grouped = w.shape.size() == s.shape.size() + 1 &&
                   std::equal(s.shape.begin(), s.shape.end(), w.shape.begin()) &&
                   w.shape.back() == units;
    require(reduced || grouped, "incompatible weight and scale shapes");
}

void select(const Options& options, const Tensors& tensors, Plan& plan) {
    auto experts = ranks(options.expert_id_whitelist);
    auto layer_order = ranks(options.layer_order);
    auto expert_order = ranks(options.expert_order);
    auto range = options.layer_range;
    if (range) require(range->first <= range->second && range->second != shared, "bad layer range");
    u64 expanded = 0, text_bytes = 0;
    for (const auto& [name, scale] : tensors) {
        if (name.ends_with("weight_packed")) {
            auto sibling = name.substr(0, name.size() - 6) + "scale";
            require(tensors.contains(sibling), "missing packed weight scale");
        }
        if (!name.ends_with("weight_scale")) continue;
        auto base = name.substr(0, name.size() - 6);
        auto packed = tensors.find(base + "_packed");
        auto plain = tensors.find(base);
        require((packed == tensors.end()) != (plain == tensors.end()), "missing or ambiguous weight");
        bool fp4 = packed != tensors.end();
        const auto& [weight_name, weight] = fp4 ? *packed : *plain;
        if (!fp4 && !scale_dtype(scale.dtype) && !float8(weight.dtype)) continue;
        require(scale_dtype(scale.dtype), "expected byte E8M0 scales");
        require(byte_storage(weight.dtype) || (fp4 ? weight.dtype == "F4" : float8(weight.dtype)),
                "unexpected MX weight dtype");
        u32 width = fp4 ? 16 : 32;
        validate_shape(weight, scale, width);
        auto ids = identify(weight_name);
        bool stacked = ids.stacked && ids.expert == shared && weight.shape.size() >= 2;
        u64 count = stacked ? weight.shape.front() : 1;
        expanded = add(expanded, count);
        require(expanded <= max_entries, "too many expert slices");
        require(count && scale.size() % count == 0 &&
                (!stacked || scale.shape.size() < 2 || scale.shape.front() == count),
                "incompatible stacked expert scales");
        if (range && (ids.layer < range->first || ids.layer > range->second)) continue;

        std::string shape;
        for (auto dim : weight.shape) {
            if (!shape.empty()) shape += 'x';
            shape += std::to_string(dim);
        }
        u64 blocks = scale.size() / count;
        auto source = plan.sources.size();
        for (u32 i = 0; i < count; ++i) {
            u32 id = stacked ? i : ids.expert;
            if (!experts.empty() && !experts.contains(id)) continue;
            if (plan.sources.size() == source)
                plan.sources.push_back({weight_name, weight.dtype, shape, weight.file, scale.file});
            text_bytes = add(text_bytes, weight_name.size() + weight.dtype.size() + shape.size());
            require(text_bytes <= max_text, "expanded tensor names and shapes exceed 32 MiB");
            auto block = mul(i, blocks);
            plan.entries.push_back({source, ids.layer, id, add(weight.begin, mul(block, width)),
                                    add(scale.begin, block), blocks, width});
        }
    }
    require(!plan.entries.empty(), "no matching MX tensors");
    auto key = [&](const Entry& e) {
        return std::tuple{priority(layer_order, e.layer), priority(expert_order, e.expert),
                          std::string_view(plan.sources[e.source].name)};
    };
    std::sort(plan.entries.begin(), plan.entries.end(),
              [&](const Entry& a, const Entry& b) { return key(a) < key(b); });
}

} // namespace

Plan plan_inputs(const Options& options) {
    require(options.index.empty() != options.shards.empty(), "provide an index or direct shards");
    Plan plan;
    WeightMap index;
    if (!options.index.empty()) parse_index(options.index, plan, index);
    else for (const auto& path : options.shards) add_shard(plan, path);
    Tensors tensors;
    Crc fingerprint;
    u64 names = 0;
    for (std::size_t i = 0; i < plan.shards.size(); ++i)
        parse_shard(plan.shards[i], i, index, tensors, fingerprint, names);
    require(index.empty() || tensors.size() == index.size(), "missing indexed tensor");
    select(options, tensors, plan);
    u64 offset = 0;
    for (auto& e : plan.entries) {
        e.offset = offset;
        offset = add(offset, aligned(e.size()));
        require(offset <= max_offset, "GGUF data exceeds file offset limit");
        fingerprint.text(plan.sources[e.source].name);
        fingerprint.number(e.expert);
        fingerprint.number(e.weight_offset);
        fingerprint.number(e.scale_offset);
        fingerprint.number(e.blocks);
    }
    plan.fingerprint = fingerprint.value();
    return plan;
}

void check_inputs(const Plan& plan) {
    for (const auto& s : plan.shards)
        require(file_bytes(s.path) == s.size && fs::last_write_time(s.path) == s.mtime,
                "shard changed during repack");
}

} // namespace mxpack::detail
