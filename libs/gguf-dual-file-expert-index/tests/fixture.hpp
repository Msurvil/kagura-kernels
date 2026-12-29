// SPDX-License-Identifier: MIT
#pragma once

#include "gguf_dual/index.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace fixture {

using namespace gguf_dual;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Buffer = std::vector<std::byte>;

enum class Layout { Packed, Individual, Fused, IndividualFused };

struct Config {
    Topology shape{2, 3, 256, 512};
    U32 type = 12; // Q4_K
    Layout layout = Layout::Packed;
    U32 shards = 1;
    U32 alignment = 32;
    U32 gap = 0;
    bool big = false;
    bool pad = false;
    bool metadata = true;
    bool all_types = false;
    std::string extra_tensor;
    bool pattern = true;
    std::string omit;
};

inline std::size_t align_size(std::size_t n, std::size_t alignment) {
    return (n + alignment - 1) / alignment * alignment;
}

inline void patch(Buffer& data, std::size_t pos, U64 value, unsigned width, bool big = false) {
    for (unsigned i = 0; i < width; ++i) {
        data.at(pos + (big ? width - i - 1 : i)) = static_cast<std::byte>(value & 255);
        value >>= 8;
    }
}

// Independent wire-format writer. Test locations refer to the serialized bytes.
struct Blob {
    struct Record {
        std::string name;
        std::size_t header, dims, type, offset, data;
    };
    struct Truth {
        U32 layer, expert;
        Projection projection;
        U32 type;
        std::size_t offset, length;
    };

    Buffer data;
    std::vector<Record> tensors;
    std::vector<Truth> truth;
    std::vector<std::pair<std::string, std::size_t>> fields;
    bool big = false;
    std::size_t base = 0;

    void put(U64 value, unsigned width) {
        auto pos = data.size();
        data.resize(pos + width);
        patch(data, pos, value, width, big);
    }

    void string(std::string_view text) {
        put(text.size(), 8);
        for (char c : text)
            data.push_back(static_cast<std::byte>(c));
    }

    void key(std::string name, unsigned kind) {
        string(name);
        put(kind, 4);
        fields.emplace_back(std::move(name), data.size());
    }

    std::size_t field(std::string_view name) const {
        for (const auto& [label, pos] : fields)
            if (label == name)
                return pos;
        throw std::logic_error("missing fixture metadata");
    }

    void scalar(std::string name, U64 value, unsigned kind = 4, unsigned width = 4) {
        key(std::move(name), kind);
        put(value, width);
    }

    void all_metadata() {
        constexpr unsigned widths[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        for (unsigned kind = 0; kind < 13; ++kind) {
            if (widths[kind]) {
                scalar("value." + std::to_string(kind), 1, kind, widths[kind]);
                key("array." + std::to_string(kind), 9);
                put(kind, 4);
                put(2, 8);
                put(0, widths[kind]);
                put(1, widths[kind]);
            }
        }
        key("nested", 9);
        put(9, 4);
        put(2, 8);
        put(8, 4);
        put(2, 8);
        string("token");
        string("");
        put(4, 4);
        put(0, 8);
    }

    void header(const Config& c, U32 shard, U64 total, U64 local) {
        big = c.big;
        data = {std::byte{'G'}, std::byte{'G'}, std::byte{'U'}, std::byte{'F'}};
        put(3, 4);
        put(local, 8);
        put(0, 8);
        if (c.shards > 1) {
            scalar("split.no", shard, 2, 2);
            scalar("split.count", c.shards, 2, 2);
            scalar("split.tensors.count", total, 5);
        }
        if (c.alignment != 32)
            scalar("general.alignment", c.alignment);
        if (shard == 0 && c.metadata) {
            key("general.architecture", 8);
            string("test");
            scalar("test.block_count", c.shape.num_layers);
            scalar("test.expert_count", c.shape.num_experts);
            scalar("test.embedding_length", c.shape.hidden_dim);
            scalar("test.feed_forward_length", c.shape.inter_dim + 32);
            scalar("test.expert_feed_forward_length", c.shape.inter_dim);
        }
        if (shard == 0 && c.all_types)
            all_metadata();
        patch(data, 16, fields.size(), 8, big);
    }
};

struct Fixture {
    std::vector<Blob> blobs;
    std::vector<FileView> views(U32 first_id) const {
        std::vector<FileView> result;
        for (const auto& blob : blobs)
            result.push_back({first_id++, blob.data});
        return result;
    }
};

inline std::size_t matrix_bytes(U32 type, std::size_t elements) {
    switch (type) {
    case 0: return elements * 4;
    case 1: return elements * 2;
    case 2: return elements / 32 * 18;
    case 8: return elements / 32 * 34;
    case 12: return elements / 256 * 144;
    case 16: return elements / 256 * 66;
    case 19: return elements / 256 * 50;
    case 39: return elements / 32 * 17;
    default: throw std::logic_error("unsupported fixture encoding");
    }
}

inline Fixture make(const Config& c) {
    struct Spec {
        std::string name;
        U32 layer, first;
        Projection projection;
    };
    const auto [layers, experts, hidden, inter] = c.shape;
    const bool packed = c.layout == Layout::Packed || c.layout == Layout::Fused;
    const bool fused = c.layout == Layout::Fused || c.layout == Layout::IndividualFused;
    const U32 count = packed ? experts : 1;
    const auto length = matrix_bytes(c.type, static_cast<std::size_t>(hidden) * inter);
    std::vector<std::vector<Spec>> specs(c.shards);
    std::size_t total = 0;
    if (!c.extra_tensor.empty())
        specs[total++ % c.shards].push_back({c.extra_tensor, 0, 0, Projection::Unknown});
    for (U32 l = 0; l < layers; ++l) {
        for (U32 e = 0; e < experts; e += count) {
            for (auto projection : projections) {
                if (fused && projection == Projection::Up)
                    continue;
                auto name = "blk." + std::to_string(l) + ".ffn_";
                if (projection == Projection::Gate)
                    name += fused ? "gate_up" : "gate";
                else
                    name += projection == Projection::Up ? "up" : "down";
                name += packed ? "_exps" : "." + std::to_string(e);
                name += ".weight";
                if (name != c.omit)
                    specs[total++ % c.shards].push_back({name, l, e, projection});
            }
        }
    }

    Fixture result;
    result.blobs.resize(c.shards);
    for (U32 shard = 0; shard < c.shards; ++shard) {
        auto& blob = result.blobs[shard];
        blob.header(c, shard, total, specs[shard].size());
        std::size_t cursor = 0;
        for (const auto& spec : specs[shard]) {
            const bool extra = spec.projection == Projection::Unknown;
            const bool split = spec.projection == Projection::Gate && fused;
            const bool down = spec.projection == Projection::Down;
            const auto header = blob.data.size();
            blob.string(spec.name);
            blob.put(extra ? 1 : packed ? 3 : 2, 4);
            const auto dims = blob.data.size();
            blob.put(down ? inter : hidden, 8);
            if (!extra) {
                blob.put(down ? hidden : inter * (split ? 2U : 1U), 8);
                if (packed)
                    blob.put(experts, 8);
            }
            const auto type = blob.data.size();
            blob.put(extra ? 0 : c.type, 4);
            if (cursor)
                cursor = align_size(cursor + c.gap, c.alignment);
            blob.tensors.push_back({spec.name, header, dims, type, blob.data.size(), cursor});
            blob.put(cursor, 8);
            if (extra) {
                cursor += hidden * 4;
                continue;
            }
            for (U32 i = 0; i < count; ++i) {
                blob.truth.push_back({spec.layer, spec.first + i, spec.projection, c.type, cursor, length});
                cursor += length;
                if (split) {
                    blob.truth.push_back({spec.layer, spec.first + i, Projection::Up, c.type, cursor, length});
                    cursor += length;
                }
            }
        }

        blob.base = align_size(blob.data.size(), c.alignment);
        auto end = blob.base + cursor;
        blob.data.resize(c.pad ? align_size(end, sector_bytes) : end);
        for (auto& t : blob.tensors)
            t.data += blob.base;
        for (auto& t : blob.truth) {
            t.offset += blob.base;
            if (c.pattern) {
                U32 state = (t.layer + 1) * 65537U + t.expert * 257U +
                            static_cast<U32>(t.projection) * 41U + c.type;
                for (std::size_t j = 0; j < t.length; ++j) {
                    state = state * 1664525U + 1013904223U;
                    blob.data[t.offset + j] = static_cast<std::byte>(state >> 24);
                }
            }
        }
    }
    return result;
}

} // namespace fixture
