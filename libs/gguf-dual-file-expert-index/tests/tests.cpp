// SPDX-License-Identifier: MIT
#include "fixture.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

std::size_t allocation_count() noexcept;

namespace {

using namespace fixture;
using Choice = PrecisionChoice;
constexpr auto core = Choice::Core;
constexpr auto tier = Choice::Tier;
constexpr auto max64 = (std::numeric_limits<U64>::max)();

[[noreturn]] void failed(const char* expr, int line) {
    throw std::runtime_error("line " + std::to_string(line) + " failed " + expr);
}

#define CHECK(expr) do { if (!(expr)) failed(#expr, __LINE__); } while (false)

Config low_config() {
    Config c;
    c.type = 19;
    return c;
}

void success(TopologyError error) {
    if (error) {
        std::cerr << error.detail << " layer " << error.layer << " expert " << error.expert
                  << " offset " << error.file_offset << " expected " << error.expected
                  << " got " << error.actual << '\n';
        throw std::runtime_error("build unexpectedly failed");
    }
}

void rejects(TopologyError error, ErrorCode expected, Choice source = tier) {
    if (!error || error.code != expected || error.source != source || error.detail.empty()) {
        std::cerr << "expected error " << static_cast<int>(expected) << " got "
                  << static_cast<int>(error.code) << ' ' << error.detail << '\n';
        throw std::runtime_error("wrong diagnostic");
    }
}

void verify(const DualExpertIndex& index, const Fixture& f, Choice precision, U32 first) {
    std::size_t checked = 0;
    for (std::size_t shard = 0; shard < f.blobs.size(); ++shard) {
        for (const auto& truth : f.blobs[shard].truth) {
            const auto* entry = index.lookup(truth.layer, truth.expert);
            const auto i = truth.layer * index.topology().num_experts + truth.expert;
            CHECK(entry == &index.entries()[i]);
            const auto& span = entry->select(precision)[truth.projection];
            CHECK(span.shard_id == shard && span.file_handle_id == first + shard);
            CHECK(span.file_offset == truth.offset && span.byte_len == truth.length);
            CHECK(span.ggml_type == truth.type);
            ++checked;
        }
    }
    CHECK(checked == index.entries().size() * 3);
}

void round_trip(const Config& a, const Config& b) {
    const auto high = make(a);
    const auto low = make(b);
    DualExpertIndex index;
    success(index.build(high.blobs[0].data, low.blobs[0].data));
    CHECK(index.topology() == a.shape);
    CHECK(index.entries().size() == a.shape.num_layers * a.shape.num_experts);
    CHECK(!index.lookup(a.shape.num_layers, 0));
    CHECK(!index.lookup(0, a.shape.num_experts));
    CHECK(!index.lookup(unknown_id, unknown_id));
    verify(index, high, core, 0);
    verify(index, low, tier, 1);
}

void packed() {
    Config a, b = low_config();
    a.extra_tensor = "output_norm.weight";
    b.extra_tensor = "blk.weight"; // The prefix and suffix share a dot.
    round_trip(a, b);
    a.type = 16;
    b.alignment = 256;
    round_trip(a, b);
    a.type = 39;
    b.type = 16;
    a.metadata = b.metadata = false;
    round_trip(a, b);
}

void individual() {
    Config a, b = low_config();
    a.layout = b.layout = Layout::Individual;
    a.shape = b.shape = {11, 12, 32, 64};
    a.type = 8;
    b.type = 39;
    a.metadata = b.metadata = false;
    round_trip(a, b);
    b.layout = Layout::Packed;
    round_trip(a, b);
}

void fused() {
    Config a, b = low_config();
    a.layout = Layout::Fused;
    b.layout = Layout::Individual;
    round_trip(a, b);
    b.layout = Layout::Fused;
    a.layout = Layout::IndividualFused;
    round_trip(a, b);
}

void shards() {
    Config a, b = low_config();
    a.layout = Layout::Fused;
    a.shards = 3;
    b.layout = Layout::Individual;
    b.shards = 4;
    b.alignment = 128;
    const auto high = make(a);
    auto low = make(b);
    auto hi = high.views(30);
    auto lo = low.views(71);
    std::reverse(hi.begin(), hi.end());
    std::reverse(lo.begin(), lo.end());
    DualExpertIndex index;
    success(index.build(hi, lo));
    verify(index, high, core, 30);
    verify(index, low, tier, 71);
    auto duplicate = hi;
    duplicate[0].file_handle_id = duplicate[1].file_handle_id;
    rejects(index.build(duplicate, lo), ErrorCode::FileSet, core);
    lo.front().file_handle_id = hi.front().file_handle_id;
    rejects(index.build(hi, lo), ErrorCode::FileSet);
    lo.pop_back();
    rejects(index.build(hi, lo), ErrorCode::FileSet);
    rejects(index.build(hi, std::span<const FileView>{}), ErrorCode::FileSet);
    auto& blob = low.blobs[2];
    patch(blob.data, blob.field("split.no"), 1, 2);
    rejects(index.build(hi, low.views(71)), ErrorCode::FileSet);
    patch(blob.data, blob.field("split.no"), 2, 2);
    patch(blob.data, blob.field("split.tensors.count"), 999, 4);
    rejects(index.build(hi, low.views(71)), ErrorCode::FileSet);
}

void metadata() {
    Config a, b = low_config();
    a.all_types = b.all_types = true;
    a.alignment = 4096;
    a.big = true;
    b.alignment = 64;
    round_trip(a, b);
    const auto high = make(a);
    const auto low = make(b);
    const auto& blob = low.blobs.front();
    auto check = [&](std::string_view key, int displacement, U64 value, unsigned width, ErrorCode code) {
        Buffer bytes = blob.data;
        patch(bytes, static_cast<std::size_t>(static_cast<int>(blob.field(key)) + displacement), value, width);
        DualExpertIndex index;
        rejects(index.build(high.blobs[0].data, bytes), code);
    };
    check("general.alignment", 0, 0, 4, ErrorCode::Alignment);
    check("general.alignment", 0, 24, 4, ErrorCode::Alignment);
    check("general.alignment", -4, 6, 4, ErrorCode::Alignment);
    check("test.block_count", 0, unknown_id, 4, ErrorCode::LayerCount);
    check("test.expert_count", 0, 0, 4, ErrorCode::ExpertCount);
    check("test.embedding_length", 0, 512, 4, ErrorCode::HiddenDim);
    check("test.expert_feed_forward_length", 0, 123, 4, ErrorCode::InterDim);
    check("test.embedding_length", -4, 13, 4, ErrorCode::Metadata);
    check("value.7", 0, 2, 1, ErrorCode::Metadata);
    check("array.7", 12, 7, 1, ErrorCode::Metadata);
    check("array.12", 4, max64, 8, ErrorCode::Overflow);
    check("nested", 0, 89, 4, ErrorCode::Metadata);
    check("nested", 4, max64, 8, ErrorCode::Truncated);
    auto nested = blob.data;
    auto pos = blob.field("nested");
    for (int depth = 0; depth < 66; ++depth) {
        patch(nested, pos, 9, 4);
        patch(nested, pos + 4, 1, 8);
        pos += 12;
    }
    DualExpertIndex index;
    rejects(index.build(high.blobs[0].data, nested), ErrorCode::Metadata);
}

void topology() {
    Config a, b = low_config();
    const auto high = make(a);
    const auto& source = high.blobs[0].data;
    DualExpertIndex index;
    success(index.build(source, make(b).blobs[0].data));
    const auto* original = index.lookup(0, 0);
    auto mismatch = [&](Config other, ErrorCode code) {
        auto error = index.build(source, make(other).blobs[0].data);
        rejects(error, code);
        CHECK(index.lookup(0, 0) == original && index.topology() == a.shape);
        return error;
    };
    auto changed = b;
    changed.shape.num_layers = 3;
    auto error = mismatch(changed, ErrorCode::LayerCount);
    CHECK(error.expected == 2 && error.actual == 3);
    changed = b;
    changed.shape.num_experts = 2;
    mismatch(changed, ErrorCode::ExpertCount);
    changed = b;
    changed.shape.hidden_dim = 512;
    mismatch(changed, ErrorCode::HiddenDim);
    changed = b;
    changed.shape.inter_dim = 256;
    mismatch(changed, ErrorCode::InterDim);
    changed = b;
    changed.layout = Layout::Individual;
    changed.omit = "blk.1.ffn_down.1.weight";
    error = mismatch(changed, ErrorCode::MissingProjection);
    CHECK(error.layer == 1 && error.expert == 1 && error.projection == Projection::Down);
    changed = b;
    changed.omit = "blk.0.ffn_up_exps.weight";
    error = mismatch(changed, ErrorCode::MissingProjection);
    CHECK(error.layer == 0 && error.projection == Projection::Up);
    error = mismatch(a, ErrorCode::Precision);
    CHECK(error.expected == a.type && error.actual == a.type && error.layer == 0);
    changed = b;
    changed.type = 1;
    mismatch(changed, ErrorCode::Precision);

    // Only the last individual core matrix has the same encoding as its
    // packed tier counterpart. Earlier experts must not mask the mismatch.
    auto individual_config = a;
    individual_config.layout = Layout::Individual;
    auto mixed = make(individual_config);
    auto& file = mixed.blobs[0];
    patch(file.data, file.tensors.back().type, b.type, 4);
    const auto packed_tier = make(b);
    error = index.build(file.data, packed_tier.blobs[0].data);
    rejects(error, ErrorCode::Precision);
    CHECK(error.layer == 1 && error.expert == 2 && error.projection == Projection::Down);
    CHECK(error.file_offset == packed_tier.blobs[0].truth.back().offset);

    b.metadata = false;
    auto low = make(b);
    auto& blob = low.blobs[0];
    for (const auto& tensor : blob.tensors)
        if (tensor.name.starts_with("blk.1."))
            blob.data[tensor.header + 12] = std::byte{'2'};
    error = index.build(source, blob.data);
    rejects(error, ErrorCode::MissingLayer);
    CHECK(error.layer == 1);

    for (const auto& tensor : blob.tensors)
        if (tensor.name.starts_with("blk.1."))
            blob.data[tensor.header + 12] = std::byte{'0'};
    rejects(index.build(source, blob.data), ErrorCode::Duplicate);
    low = make(b);
    auto& data = low.blobs[0].data;
    patch(data, low.blobs[0].tensors[1].dims + 8, 256, 8);
    error = index.build(source, data);
    rejects(error, ErrorCode::InterDim);
    CHECK(error.projection == Projection::Up && error.shard_id == 0);
}

void malformed() {
    Config a, b = low_config();
    const auto high = make(a);
    const auto low = make(b);
    const auto& source = high.blobs[0].data;
    const auto& blob = low.blobs.front();
    const auto& t = blob.tensors.front();
    DualExpertIndex index;
    auto broken = [&](std::size_t offset, U64 value, unsigned width, ErrorCode code) {
        auto bytes = blob.data;
        patch(bytes, offset, value, width);
        const auto error = index.build(source, bytes);
        rejects(error, code);
        return error;
    };
    broken(0, 0, 4, ErrorCode::Magic);
    broken(4, 2, 4, ErrorCode::Version);
    broken(8, max64, 8, ErrorCode::Truncated);
    broken(16, max64, 8, ErrorCode::Truncated);
    broken(24, max64, 8, ErrorCode::Truncated);
    broken(t.header, max64, 8, ErrorCode::Truncated);
    broken(t.header + 12, 'x', 1, ErrorCode::TensorName);
    broken(t.dims - 4, 5, 4, ErrorCode::TensorShape);
    broken(t.dims, 0, 8, ErrorCode::TensorShape);
    broken(t.dims, 255, 8, ErrorCode::TensorShape);
    broken(t.dims + 8, max64, 8, ErrorCode::Overflow);
    broken(t.dims + 16, 2, 8, ErrorCode::ExpertCount);
    broken(t.type, 4, 4, ErrorCode::TensorType);
    broken(t.type, unknown_id, 4, ErrorCode::TensorType);
    broken(t.offset, 7, 8, ErrorCode::Alignment);
    broken(t.offset, max64, 8, ErrorCode::Overflow);
    broken(blob.tensors[1].offset, 0, 8, ErrorCode::Overlap);
    const auto bounds = broken(t.offset, U64{1} << 42, 8, ErrorCode::TensorBounds);
    CHECK(bounds.layer == 0 && bounds.file_handle_id == 1 && bounds.file_offset == (U64{1} << 42) + blob.base);
    for (std::size_t n = 0; n < blob.base; ++n)
        CHECK(index.build(Bytes(blob.data).first(n), source));
    rejects(index.build(source, Bytes(blob.data).first(blob.data.size() - 1)), ErrorCode::TensorBounds);
    rejects(index.build(Bytes{}, blob.data), ErrorCode::Truncated, core);
    b.layout = Layout::Fused;
    auto fused_file = make(b);
    auto& f = fused_file.blobs[0];
    patch(f.data, f.tensors[0].dims + 8, 1023, 8);
    rejects(index.build(source, f.data), ErrorCode::TensorShape);

    // Deliberately unaligned mapping. The parser may not dereference typed pointers into it.
    Buffer shifted(1);
    shifted.insert(shifted.end(), blob.data.begin(), blob.data.end());
    success(index.build(source, Bytes(shifted).subspan(1)));
}

void replay(const Config& a, const Config& b, PlanOptions options) {
    auto high = make(a);
    auto low = make(b);
    auto hi = high.views(50);
    auto lo = low.views(3);
    DualExpertIndex index;
    success(index.build(hi, lo));
    verify(index, high, core, 50);
    verify(index, low, tier, 3);
    constexpr std::array<Request, 7> requests{{
        {1, 2, tier}, {0, 0, core}, {1, 1, core}, {0, 1, tier},
        {1, 2, tier}, {1, 2, core}, {0, 2, tier}
    }};
    std::array<ReadSegment, requests.size() * 3> scratch{};
    std::vector<ReadSegment> segments(1024);
    std::vector<Scatter> scatter(2048);
    auto result = plan_reads(index, requests, scratch, segments, scatter, options);
    CHECK(result.ok());
    segments.resize(result.segment_count);
    scatter.resize(result.scatter_count);
    CHECK(!segments.empty() && scatter.size() >= requests.size() * 3);
    std::vector<Buffer> reads;
    for (std::size_t i = 0; i < segments.size(); ++i) {
        const auto& s = segments[i];
        CHECK(s.aligned_offset % 4096 == 0 && s.aligned_len % 4096 == 0);
        CHECK(s.aligned_len && s.aligned_len <= options.max_io_bytes);
        if (i) {
            const auto& prev = segments[i - 1];
            CHECK(prev.file_handle_id < s.file_handle_id ||
                  (prev.file_handle_id == s.file_handle_id &&
                   prev.aligned_offset + prev.aligned_len <= s.aligned_offset));
        }
        const auto id = s.file_handle_id;
        auto bytes = id >= 50 ? hi.at(id - 50).bytes : lo.at(id - 3).bytes;
        CHECK(s.aligned_offset < bytes.size());
        const auto offset = static_cast<std::size_t>(s.aligned_offset);
        const auto length = static_cast<std::size_t>(s.aligned_len);
        CHECK(offset + length <= align_size(bytes.size(), 4096));
        // Simulate a short final sector on an unpadded file.
        reads.emplace_back(length, std::byte{0xCD});
        std::memcpy(reads.back().data(), bytes.data() + offset, (std::min)(length, bytes.size() - offset));
    }

    std::size_t next = 0;
    for (std::size_t i = 0; i < requests.size(); ++i) {
        auto [layer, expert, precision] = requests[i];
        const auto& source = precision == core ? high : low;
        for (auto p : projections) {
            const auto& span = index.lookup(layer, expert)->select(precision)[p];
            const auto& bytes = source.blobs.at(span.shard_id).data;
            Buffer recovered;
            while (next < scatter.size() && scatter[next].request_idx == i && scatter[next].projection == p) {
                const auto& part = scatter[next++];
                const auto& s = segments.at(part.segment_idx);
                CHECK(s.file_handle_id == span.file_handle_id);
                CHECK(part.byte_len && part.sub_offset + part.byte_len <= s.aligned_len);
                CHECK(part.projection_offset == recovered.size());
                CHECK(s.aligned_offset + part.sub_offset == span.file_offset + recovered.size());
                const auto* ptr = reads.at(part.segment_idx).data() + part.sub_offset;
                recovered.insert(recovered.end(), ptr, ptr + part.byte_len);
            }
            CHECK(recovered.size() == span.byte_len);
            CHECK(std::memcmp(recovered.data(), bytes.data() + span.file_offset, recovered.size()) == 0);
        }
    }
    CHECK(next == scatter.size());
}

void recovery() {
    Config a, b = low_config();
    a.layout = Layout::Fused;
    a.shards = 2;
    a.pad = true;
    b.layout = Layout::Individual;
    b.shards = 3;
    b.alignment = 64;
    replay(a, b, {});
    replay(a, b, {0, 4096});
    a.layout = Layout::IndividualFused;
    b.layout = Layout::Packed;
    b.gap = 8192;
    replay(a, b, {8192, 65536});
    replay(a, b, {max64, 8400});
}

void sectors() {
    Config a, b;
    a.shape = b.shape = {3, 9, 32, 160};
    a.type = 8;
    a.gap = 5000;
    b.type = 39;
    b.layout = Layout::IndividualFused;
    b.gap = 6000;
    const auto high = make(a);
    const auto low = make(b);
    DualExpertIndex index;
    success(index.build(high.blobs[0].data, low.blobs[0].data));
    std::array<Request, 16> requests{};
    std::array<ReadSegment, 48> scratch{};
    std::array<ReadSegment, 144> forward{}, reverse{};
    std::array<Scatter, 144> scatter{};
    U32 state = 7;
    for (U32 trial = 0; trial < 100; ++trial) {
        // Mark every requested physical sector directly from the fixture.
        std::array<std::array<bool, 256>, 2> wanted{};
        for (auto& r : requests) {
            state = state * 1664525U + 1013904223U;
            const auto id = (state >> 16) % 2;
            r = {state % 3, (state >> 8) % 9, id == 0 ? core : tier};
            for (auto t : (id == 0 ? high : low).blobs[0].truth) {
                if (t.layer == r.layer && t.expert == r.expert)
                    for (auto s = t.offset / 4096; s <= (t.offset + t.length - 1) / 4096; ++s)
                        wanted[id].at(s) = true;
            }
        }
        const PlanOptions options{trial % 2 * 8192, (trial % 11 + 1) * 4096};
        const auto p = plan_reads(index, requests, scratch, forward, scatter, options);
        std::reverse(requests.begin(), requests.end());
        const auto q = plan_reads(index, requests, scratch, reverse, scatter, options);
        CHECK(p.ok() && q.ok() && p.segment_count == q.segment_count);
        auto read = decltype(wanted){};
        for (std::size_t i = 0; i < p.segment_count; ++i) {
            const auto [id, offset, size] = forward[i];
            CHECK(id == reverse[i].file_handle_id && offset == reverse[i].aligned_offset);
            CHECK(size == reverse[i].aligned_len && size && size <= options.max_io_bytes);
            CHECK(size % 4096 == 0 && offset % 4096 == 0);
            for (auto s = offset / 4096; s < (offset + size) / 4096; ++s) {
                CHECK(!read.at(id).at(s));
                CHECK(wanted[id][s] || options.max_gap_bytes > 0);
                read[id][s] = true;
                wanted[id][s] = false;
            }
        }
        CHECK(wanted == decltype(wanted){});
    }
}

void limits() {
    Config a, b;
    a.shape = b.shape = {1, 2, 32, 32};
    a.type = 8;
    b.type = 39;
    a.gap = b.gap = a.alignment = b.alignment = 4096;
    DualExpertIndex index;
    success(index.build(make(a).blobs[0].data, make(b).blobs[0].data));
    std::array<Request, 4> batch{{{0, 0, core}, {0, 1, core}, {0, 0, core}, {0, 0, tier}}};
    std::array<ReadSegment, 12> scratch{}, segments{};
    std::array<Scatter, 12> scatter{};
    auto plan = [&](U64 gap, U64 limit) {
        return plan_reads(index, batch, scratch, segments, scatter, {gap, limit});
    };
    auto p = plan(4095, max64);
    CHECK(p.ok() && p.segment_count == 6 && p.scatter_count == 12);
    for (std::size_t i = 0; i < 6; ++i) {
        CHECK(segments[i].aligned_offset == 4096 + 8192 * (i % 3));
        CHECK(segments[i].file_handle_id == i / 3 && segments[i].aligned_len == 4096);
    }
    CHECK(scatter[3].segment_idx == 0 && scatter[3].sub_offset == 1088);
    CHECK(scatter[6].segment_idx == 0 && scatter[6].sub_offset == 0);
    p = plan(4096, 20480);
    CHECK(p.ok() && p.segment_count == 2);
    CHECK(segments[0].aligned_offset == 4096 && segments[0].aligned_len == 20480);
    p = plan(max64, 12289);
    CHECK(p.ok() && p.segment_count == 4 && segments[0].aligned_len == 12288);
    CHECK(segments[1].aligned_offset == 20480 && segments[1].aligned_len == 4096);
    CHECK(plan(0, 4095).error == PlanError::InvalidLimit);
    CHECK(plan_reads(index, {}, {}, {}, {}).ok());
    CHECK(plan_reads(index, batch, {}, segments, scatter).error == PlanError::ScratchCapacity);
    p = plan_reads(index, batch, scratch, {}, scatter);
    CHECK(p.error == PlanError::SegmentCapacity && p.segment_count == 6);
    p = plan_reads(index, batch, scratch, segments, std::span(scatter).first(11));
    CHECK(p.error == PlanError::ScatterCapacity && p.scatter_count == 12);
    batch[0].layer = 1;
    CHECK(plan(0, 4096).error == PlanError::InvalidRequest);
    batch[0] = {0, 2, tier};
    CHECK(plan(0, 4096).error == PlanError::InvalidRequest);
    batch[0] = {0, 0, static_cast<Choice>(7)};
    CHECK(plan(0, 4096).error == PlanError::InvalidRequest);
}

void allocations() {
    Config a, b = low_config();
    a.layout = Layout::Fused;
    const auto before = allocation_count();
    DualExpertIndex index;
    success(index.build(make(a).blobs[0].data, make(b).blobs[0].data));
    CHECK(allocation_count() > before);
    std::array<Request, 32> batch{};
    std::array<ReadSegment, 96> scratch{};
    std::array<ReadSegment, 512> segments{};
    std::array<Scatter, 2048> scatter{};
    for (U32 i = 0; i < batch.size(); ++i)
        batch[i] = {i % 2, i % 3, i % 4 == 0 ? tier : core};
    U64 checksum = 0;
    const auto start = allocation_count();
    for (U32 i = 0; i < 500; ++i) {
        checksum += index.lookup(i % 2, i % 3)->core.down.file_offset;
        auto p = plan_reads(index, batch, scratch, segments, scatter, {4096, 8192});
        CHECK(p.ok());
        checksum += p.segment_count + scatter[p.scatter_count - 1].sub_offset;
    }
    CHECK(allocation_count() == start && checksum != 0);
}

void mutations() {
    Config a, b;
    a.shape = b.shape = {2, 2, 32, 64};
    a.type = 8;
    b.type = 39;
    a.all_types = true;
    a.layout = Layout::Fused;
    b.layout = Layout::Individual;
    const auto high = make(a);
    const auto low = make(b);
    const auto& h = high.blobs.front();
    const auto& l = low.blobs.front();
    U32 state = 781239;
    auto random = [&]() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    };
    Buffer mutated;
    U32 rejected = 0;
    const auto start = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < 10000; ++i) {
        const bool mutate_high = random() & 1;
        const auto& original = mutate_high ? h : l;
        mutated = original.data;
        // Focus on lengths, tags, names, dimensions and offsets, not opaque weight bytes.
        const auto flips = 1 + random() % 4;
        for (unsigned j = 0; j < flips; ++j) {
            auto pos = random() % original.base;
            mutated[pos] ^= static_cast<std::byte>(1U << (random() % 8));
        }
        if (i % 7 == 0)
            mutated.resize(random() % mutated.size());
        const Bytes x = mutate_high ? mutated : h.data;
        const Bytes y = mutate_high ? l.data : mutated;
        DualExpertIndex index;
        auto error = index.build(x, y);
        if (error) {
            ++rejected;
            CHECK(!error.detail.empty() && index.entries().empty());
        } else {
            CHECK(index.topology() == a.shape);
            for (const auto& entry : index.entries()) {
                for (auto p : projections) {
                    CHECK(entry.core[p].file_offset <= x.size());
                    CHECK(entry.core[p].byte_len <= x.size() - entry.core[p].file_offset);
                    CHECK(entry.tier[p].file_offset <= y.size());
                    CHECK(entry.tier[p].byte_len <= y.size() - entry.tier[p].file_offset);
                }
            }
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "10000 mutations, " << rejected << " rejected in " << seconds << " s\n";
    CHECK(rejected > 5000 && rejected < 10000);
    CHECK(seconds < 2.0);
}

} // namespace

int main(int argc, char** argv) {
    const std::pair<std::string_view, void (*)()> tests[] = {
        {"packed", packed}, {"individual", individual}, {"fused", fused},
        {"shards", shards}, {"metadata", metadata}, {"topology", topology},
        {"malformed", malformed}, {"recovery", recovery}, {"sectors", sectors}, {"limits", limits},
        {"allocations", allocations}, {"mutations", mutations}
    };
    if (argc != 2)
        return 2;
    try {
        for (const auto& [name, run] : tests) {
            if (name == argv[1]) {
                run();
                return 0;
            }
        }
        return 2;
    } catch (const std::exception& ex) {
        std::cerr << argv[1] << " failed: " << ex.what() << '\n';
        return 1;
    }
}
