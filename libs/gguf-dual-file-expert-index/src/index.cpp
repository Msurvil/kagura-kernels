// SPDX-License-Identifier: MIT
#include "format.hpp"

#include <charconv>
#include <new>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace gguf_dual {
namespace {

using namespace format;

void agree(U32& field, U64 value, ErrorCode code, Text detail, const Context& ctx) {
    if (!value || value > unknown_id || (field && field != value))
        ctx.fail(code, detail, field, value);
    field = static_cast<U32>(value);
}

void compare(Topology& shape, const Topology& other, const Context& ctx) {
    agree(shape.num_layers, other.num_layers, ErrorCode::LayerCount, "layer count mismatch", ctx);
    agree(shape.num_experts, other.num_experts, ErrorCode::ExpertCount, "expert count mismatch", ctx);
    agree(shape.hidden_dim, other.hidden_dim, ErrorCode::HiddenDim, "hidden dimension mismatch", ctx);
    agree(shape.inter_dim, other.inter_dim, ErrorCode::InterDim, "intermediate dimension mismatch", ctx);
}

U32 ordinal(Text text, const Context& ctx) {
    U32 value = 0;
    if (text.empty())
        ctx.fail(ErrorCode::TensorName, "missing layer or expert index");
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end || value == unknown_id)
        ctx.fail(ErrorCode::TensorName, "invalid layer or expert index");
    return value;
}

struct ExpertName {
    bool packed = false;
    bool fused = false;
};

// Ordinary dense blocks, shared experts and router weights are not expert slices.
ExpertName parse_name(Text name, Context& ctx) {
    ctx.layer = ctx.expert = unknown_id;
    ctx.projection = Projection::Unknown;
    constexpr Text prefix = "blk.", suffix = ".weight";
    if (name.size() < prefix.size() + suffix.size() ||
        !name.starts_with(prefix) || !name.ends_with(suffix))
        return {};
    name.remove_prefix(prefix.size());
    name.remove_suffix(suffix.size());
    auto dot = name.find('.');
    if (dot == Text::npos)
        return {};
    const auto layer = name.substr(0, dot);
    name.remove_prefix(dot + 1);

    const bool packed = name.ends_with("_exps");
    Text expert;
    if (packed)
        name.remove_suffix(5);
    else {
        dot = name.find('.');
        if (dot == Text::npos)
            return {};
        expert = name.substr(dot + 1);
        name = name.substr(0, dot);
    }
    const bool fused = name == "ffn_gate_up";
    if (name == "ffn_gate" || fused)
        ctx.projection = Projection::Gate;
    else if (name == "ffn_up")
        ctx.projection = Projection::Up;
    else if (name == "ffn_down")
        ctx.projection = Projection::Down;
    else
        return {};
    ctx.layer = ordinal(layer, ctx);
    ctx.expert = packed ? 0 : ordinal(expert, ctx);
    return {packed, fused};
}

struct Tensor {
    Text name;
    std::array<U64, 4> dims{1, 1, 1, 1};
    U32 rank, type;
    U64 offset;
};

// One run represents an entire packed projection or one individual matrix.
struct Run {
    U32 layer, first, count;
    Projection projection;
    TensorSpan slice;
    U64 stride;
};

class Directory {
public:
    explicit Directory(PrecisionChoice source) { ctx_.source = source; }

    Topology parse(std::span<const FileView> files) {
        if (files.empty() || files.size() > unknown_id)
            ctx_.fail(ErrorCode::FileSet, "invalid number of shards", 1, files.size());
        std::vector<bool> seen(files.size());
        for (std::size_t i = 0; i < files.size(); ++i) {
            ctx_.shard_id = static_cast<U32>(i);
            ctx_.file_handle_id = files[i].file_handle_id;
            ctx_.file_offset = 0;
            parse_file(files[i].bytes, seen);
        }

        ctx_.file_offset = 0;
        ctx_.file_handle_id = ctx_.shard_id = unknown_id;
        if (split_total_ && split_total_ != names_.size())
            ctx_.fail(ErrorCode::FileSet, "split tensor total mismatch", split_total_, names_.size());
        std::sort(names_.begin(), names_.end());
        if (std::adjacent_find(names_.begin(), names_.end()) != names_.end())
            ctx_.fail(ErrorCode::Duplicate, "duplicate tensor name in file set");

        if (runs_.empty())
            ctx_.fail(ErrorCode::MissingLayer, "file set contains no expert weights");
        if (!hints_.inter_dim)
            hints_.inter_dim = dense_inter_;
        if (!shape_.num_experts)
            shape_.num_experts = max_experts_;
        compare(hints_, shape_, ctx_);
        validate_coverage();
        return shape_;
    }

    // Both directories cover exactly the same ordered (layer, projection,
    // expert) sequence. Walk the intersections of their runs, even when one
    // side uses a single packed matrix and the other has individual tensors.
    void validate_precision(const Directory& core) {
        auto high = core.runs_.begin();
        for (const auto& low : runs_) {
            const U32 end = low.first + low.count;
            U32 expert = low.first;
            while (expert < end) {
                if (high->slice.ggml_type == low.slice.ggml_type ||
                    high->slice.byte_len <= low.slice.byte_len) {
                    locate(low);
                    ctx_.expert = expert;
                    ctx_.file_offset = ctx_.add(low.slice.file_offset, ctx_.mul(expert - low.first, low.stride));
                    ctx_.fail(ErrorCode::Precision, "tier must use fewer bytes per weight than core",
                              high->slice.ggml_type, low.slice.ggml_type);
                }
                const U32 high_end = high->first + high->count;
                expert = (std::min)(end, high_end);
                if (expert == high_end)
                    ++high;
            }
        }
    }

    void populate(std::span<DualExpertEntry> entries) const {
        for (const Run& run : runs_) {
            // The matrix bounds and coverage were checked before allocation.
            auto idx = static_cast<std::size_t>(run.layer) * shape_.num_experts + run.first;
            auto slice = run.slice;
            for (U32 i = 0; i < run.count; ++i, ++idx) {
                auto& entry = entries[idx];
                auto& dest = ctx_.source == PrecisionChoice::Tier ? entry.tier : entry.core;
                if (run.projection == Projection::Gate)
                    dest.gate = slice;
                else if (run.projection == Projection::Up)
                    dest.up = slice;
                else
                    dest.down = slice;
                if (i + 1 < run.count)
                    slice.file_offset += run.stride;
            }
        }
    }

private:
    void hint(const Metadata& field) {
        const auto dot = field.key.rfind('.');
        if (dot == Text::npos || dot == 0 ||
            (!architecture_.empty() && field.key.substr(0, dot) != architecture_))
            return;
        auto key = field.key.substr(dot + 1);
        auto declare = [&](U32& target, ErrorCode code) {
            if (field.kind != Kind::UInt32)
                ctx_.fail(ErrorCode::Metadata, "topology fields must be uint32");
            agree(target, field.value, code, "invalid or inconsistent topology metadata", ctx_);
        };
        if (key == "block_count")
            declare(hints_.num_layers, ErrorCode::LayerCount);
        else if (key == "expert_count")
            declare(hints_.num_experts, ErrorCode::ExpertCount);
        else if (key == "embedding_length")
            declare(hints_.hidden_dim, ErrorCode::HiddenDim);
        else if (key == "expert_feed_forward_length")
            declare(hints_.inter_dim, ErrorCode::InterDim);
        else if (key == "feed_forward_length" && field.kind != Kind::Array)
            declare(dense_inter_, ErrorCode::InterDim);
    }

    U64 read_metadata(Reader& reader, U64 count, std::vector<bool>& seen) {
        if (count > reader.remaining() / 14)
            ctx_.fail(ErrorCode::Truncated, "metadata count exceeds file capacity");
        std::vector<Metadata> fields;
        for (U64 i = 0; i < count; ++i)
            fields.push_back(reader.metadata());
        std::sort(fields.begin(), fields.end(), [](const Metadata& a, const Metadata& b) {
            return a.key < b.key;
        });
        Text last;
        for (const auto& field : fields) {
            ctx_.file_offset = field.offset;
            if (field.key == last)
                ctx_.fail(ErrorCode::Duplicate, "duplicate metadata key");
            last = field.key;
            if (field.key == "general.architecture") {
                if (field.kind != Kind::String || field.text.empty() ||
                    (!architecture_.empty() && architecture_ != field.text))
                    ctx_.fail(ErrorCode::Metadata, "invalid or inconsistent architecture");
                architecture_ = field.text;
            }
        }
        U64 alignment = 32;
        bool numbered = false, counted = false;
        for (const auto& field : fields) {
            ctx_.file_offset = field.offset;
            const U64 n = field.value;
            if (field.key == "general.alignment") {
                if (field.kind != Kind::UInt32 || n < 8 || (n & (n - 1)))
                    ctx_.fail(ErrorCode::Alignment, "expected power-of-two alignment >= 8", 32, n);
                alignment = n;
            } else if (field.key == "split.count") {
                if (field.kind != Kind::U16 || n != seen.size())
                    ctx_.fail(ErrorCode::FileSet, "split count mismatch", seen.size(), n);
                counted = true;
            } else if (field.key == "split.no") {
                if (field.kind != Kind::U16 || n >= seen.size())
                    ctx_.fail(ErrorCode::FileSet, "invalid shard number", seen.size() - 1, n);
                ctx_.shard_id = static_cast<U32>(n);
                numbered = true;
            } else if (field.key == "split.tensors.count") {
                if (field.kind != Kind::I32 || n > 0x7fffffff)
                    ctx_.fail(ErrorCode::FileSet, "invalid split tensor total");
                agree(split_total_, n, ErrorCode::FileSet, "split totals disagree", ctx_);
            } else {
                hint(field);
            }
        }
        if (seen.size() > 1 && counted != numbered)
            ctx_.fail(ErrorCode::FileSet, "incomplete split numbering");
        if (seen[ctx_.shard_id])
            ctx_.fail(ErrorCode::FileSet, "duplicate shard number");
        seen[ctx_.shard_id] = true;
        return alignment;
    }

    void parse_file(Bytes file, std::vector<bool>& seen) {
        Reader reader(file, ctx_);
        reader.header();
        const U64 count = reader.u64();
        const U64 alignment = read_metadata(reader, reader.u64(), seen);
        if (count > reader.remaining() / 33)
            ctx_.fail(ErrorCode::Truncated, "tensor count exceeds file capacity");
        std::vector<Tensor> tensors;
        for (U64 i = 0; i < count; ++i) {
            Tensor t{};
            t.name = reader.string();
            if (t.name.empty() || t.name.size() > 64 || t.name.find('\0') != Text::npos)
                ctx_.fail(ErrorCode::TensorName, "invalid tensor name");
            t.rank = reader.u32();
            if (!t.rank || t.rank > t.dims.size())
                ctx_.fail(ErrorCode::TensorShape, "tensor rank outside [1,4]", 4, t.rank);
            for (U32 j = 0; j < t.rank; ++j) {
                t.dims[j] = reader.u64();
                if (!t.dims[j])
                    ctx_.fail(ErrorCode::TensorShape, "zero tensor dimension");
            }
            t.type = reader.u32();
            t.offset = reader.u64();
            tensors.push_back(t);
            names_.push_back(t.name);
        }

        const U64 base = ctx_.add(reader.position(), alignment - 1) & ~(alignment - 1);
        if (base > file.size())
            ctx_.fail(ErrorCode::Truncated, "tensor data alignment past EOF", base, file.size());
        std::sort(tensors.begin(), tensors.end(), [](const Tensor& a, const Tensor& b) {
            return a.offset < b.offset;
        });
        U64 prior_end = base;
        for (const Tensor& t : tensors) {
            auto name = parse_name(t.name, ctx_);
            ctx_.file_offset = t.offset;
            const auto start = ctx_.add(base, t.offset);
            ctx_.file_offset = start;
            if (t.offset % alignment)
                ctx_.fail(ErrorCode::Alignment, "unaligned tensor offset", alignment, t.offset);
            if (start < prior_end)
                ctx_.fail(ErrorCode::Overlap, "overlapping tensor data", prior_end, start);

            const auto block = encoding(t.type, ctx_);
            if (t.dims[0] % block.elements)
                ctx_.fail(ErrorCode::TensorShape, "partial GGML row block", block.elements, t.dims[0]);
            const auto row = ctx_.mul(t.dims[0] / block.elements, block.bytes);
            const auto matrix = ctx_.mul(row, t.dims[1]);
            prior_end = ctx_.add(start, ctx_.mul(matrix, ctx_.mul(t.dims[2], t.dims[3])));
            if (prior_end > file.size())
                ctx_.fail(ErrorCode::TensorBounds, "tensor extends past EOF", file.size(), prior_end);
            if (ctx_.projection != Projection::Unknown) {
                if (!block.weight)
                    ctx_.fail(ErrorCode::TensorType, "integer expert weight", 0, t.type);
                record(t, name, matrix);
            }
        }
        ctx_.layer = ctx_.expert = unknown_id;
        ctx_.projection = Projection::Unknown;
    }

    void record(const Tensor& t, ExpertName name, U64 matrix) {
        const U32 rank = name.packed ? 3 : 2;
        if (t.rank != rank)
            ctx_.fail(ErrorCode::TensorShape, "wrong expert tensor rank", rank, t.rank);
        if (name.packed)
            agree(shape_.num_experts, t.dims[2], ErrorCode::ExpertCount, "packed expert count mismatch", ctx_);
        if (name.fused && t.dims[1] % 2)
            ctx_.fail(ErrorCode::TensorShape, "odd fused gate/up output dimension");

        const bool down = ctx_.projection == Projection::Down;
        const U64 out = t.dims[1] / (name.fused ? 2 : 1);
        agree(shape_.hidden_dim, down ? out : t.dims[0], ErrorCode::HiddenDim,
              "inconsistent expert hidden dimension", ctx_);
        agree(shape_.inter_dim, down ? t.dims[0] : out, ErrorCode::InterDim,
              "inconsistent expert intermediate dimension", ctx_);

        const U32 count = static_cast<U32>(t.dims[2]);
        shape_.num_layers = (std::max)(shape_.num_layers, ctx_.layer + 1);
        max_experts_ = (std::max)(max_experts_, ctx_.expert + count);
        TensorSpan span{ctx_.shard_id, ctx_.file_handle_id, ctx_.file_offset,
                        name.fused ? matrix / 2 : matrix, t.type};
        runs_.push_back({ctx_.layer, ctx_.expert, count, ctx_.projection, span, matrix});
        if (name.fused) {
            span.file_offset = ctx_.add(span.file_offset, span.byte_len);
            runs_.push_back({ctx_.layer, ctx_.expert, count, Projection::Up, span, matrix});
        }
    }

    void locate(const Run& run) {
        ctx_.layer = run.layer;
        ctx_.projection = run.projection;
        ctx_.expert = run.first;
        ctx_.shard_id = run.slice.shard_id;
        ctx_.file_handle_id = run.slice.file_handle_id;
        ctx_.file_offset = run.slice.file_offset;
    }

    void validate_coverage() {
        std::sort(runs_.begin(), runs_.end(), [](const Run& a, const Run& b) {
            return std::tie(a.layer, a.projection, a.first) < std::tie(b.layer, b.projection, b.first);
        });
        auto it = runs_.begin();
        for (U32 layer = 0; layer < shape_.num_layers; ++layer) {
            ctx_.layer = layer;
            ctx_.expert = unknown_id;
            ctx_.projection = Projection::Unknown;
            if (it == runs_.end() || it->layer != layer)
                ctx_.fail(ErrorCode::MissingLayer, "no expert weights for layer");
            for (auto projection : projections) {
                U32 next = 0;
                ctx_.projection = projection;
                while (it != runs_.end() && it->layer == layer && it->projection == projection) {
                    if (it->first >= shape_.num_experts) {
                        locate(*it);
                        ctx_.fail(ErrorCode::ExpertCount, "expert outside packed range",
                                  shape_.num_experts, it->first + 1);
                    }
                    if (it->first < next) {
                        locate(*it);
                        ctx_.fail(ErrorCode::Duplicate, "expert projection defined twice", next, it->first);
                    }
                    if (it->first > next)
                        break;
                    next += it->count; // Packed runs start at 0; individual runs have count 1.
                    ++it;
                }
                if (next != shape_.num_experts) {
                    ctx_.expert = next;
                    ctx_.fail(ErrorCode::MissingProjection, "missing expert projection", shape_.num_experts, next);
                }
            }
        }
    }

    Context ctx_;
    Text architecture_;
    U32 split_total_ = 0, dense_inter_ = 0, max_experts_ = 0;
    Topology hints_{}, shape_{};
    std::vector<Text> names_;
    std::vector<Run> runs_;
};

} // namespace

TopologyError DualExpertIndex::build(std::span<const FileView> core,
                                     std::span<const FileView> tier) noexcept {
    try {
        std::vector<std::pair<U32, PrecisionChoice>> handles;
        for (const auto& file : core)
            handles.emplace_back(file.file_handle_id, PrecisionChoice::Core);
        for (const auto& file : tier)
            handles.emplace_back(file.file_handle_id, PrecisionChoice::Tier);
        std::sort(handles.begin(), handles.end());
        Context ctx;
        for (std::size_t i = 1; i < handles.size(); ++i) {
            if (handles[i].first == handles[i - 1].first) {
                ctx.file_handle_id = handles[i].first;
                ctx.source = handles[i].second;
                ctx.fail(ErrorCode::FileSet, "file handle IDs must be globally unique");
            }
        }

        Directory high(PrecisionChoice::Core), low(PrecisionChoice::Tier);
        auto shape = high.parse(core);
        const auto other = low.parse(tier);
        ctx.source = PrecisionChoice::Tier;
        compare(shape, other, ctx);
        low.validate_precision(high);

        std::vector<DualExpertEntry> entries;
        const auto count = ctx.mul(shape.num_layers, shape.num_experts);
        if (count > entries.max_size())
            ctx.fail(ErrorCode::Overflow, "index size exceeds address space", entries.max_size(), count);
        entries.resize(static_cast<std::size_t>(count));
        high.populate(entries);
        low.populate(entries);
        entries_.swap(entries);
        topology_ = shape;
        return {};
    } catch (const TopologyError& error) {
        return error;
    } catch (const std::bad_alloc&) {
        return {ErrorCode::Allocation, "insufficient memory to build index"};
    } catch (const std::length_error&) {
        return {ErrorCode::Overflow, "directory size exceeds address space"};
    }
}

} // namespace gguf_dual
