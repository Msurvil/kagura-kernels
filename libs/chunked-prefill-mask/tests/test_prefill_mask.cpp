// SPDX-License-Identifier: MIT
#include "../examples/storage.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>

namespace {

using namespace chunked_prefill_mask;
using std::int32_t;
using std::size_t;
using std::uint64_t;

size_t trial = 0;

[[noreturn]] void fail(const char* expr, int line) {
    std::cerr << "Check failed on line " << line << ", trial " << trial << " (" << expr << ")\n";
    std::exit(1);
}

#define CHECK(expr) do { if (!(expr)) fail(#expr, __LINE__); } while (false)

struct Token {
    size_t sequence;
    int32_t document;
    int32_t pos;
};

// Expand each token independently. A document is a contiguous run of a
// label, even if a later document reuses the label.
struct Oracle {
    std::vector<int32_t> cu_q{0}, cu_k{0}, positions;
    std::vector<std::int64_t> slots;
    std::vector<unsigned char> dense;

    explicit Oracle(Batch batch) {
        std::vector<Token> queries, keys;
        for (size_t i = 0; i < batch.sequences.size(); ++i) {
            const auto& seq = batch.sequences[i];
            int32_t doc = 0;
            int32_t last = seq.doc_id;
            for (int32_t pos = 0; pos < seq.cached_len + seq.chunk_len; ++pos) {
                int32_t label = seq.doc_id;
                for (auto start : seq.document_starts) {
                    if (pos >= start.position) label = start.doc_id;
                }
                doc += (label != last);
                last = label;
                keys.push_back({i, doc, pos});
                if (pos >= seq.cached_len) {
                    queries.push_back(keys.back());
                    positions.push_back(pos);
                    const auto page = seq.block_table[static_cast<size_t>(pos / batch.page_size)];
                    slots.push_back(static_cast<std::int64_t>(page) * batch.page_size +
                                    pos % batch.page_size);
                }
            }
            cu_q.push_back(static_cast<int32_t>(queries.size()));
            cu_k.push_back(static_cast<int32_t>(keys.size()));
        }
        dense.reserve(queries.size() * keys.size());
        for (auto q : queries) {
            const auto& seq = batch.sequences[q.sequence];
            const auto prefix = seq.prefix_bidirectional_len;
            for (auto k : keys) {
                const bool isolated = q.sequence == k.sequence && q.document == k.document;
                const bool causal = k.pos <= q.pos;
                const bool bidirectional = q.pos < prefix && k.pos < prefix;
                const bool recent = !seq.sliding_window || q.pos - k.pos < seq.sliding_window;
                dense.push_back(isolated && (causal || bidirectional) && recent);
            }
        }
    }
};

void compare(Batch batch) {
    const Oracle oracle(batch);
    const auto [status, l] = measure(batch);
    CHECK(status == Status::ok);
    CHECK(l.cu_size == batch.sequences.size() + 1);
    CHECK(l.total_q == oracle.positions.size());
    CHECK(l.total_k == static_cast<size_t>(oracle.cu_k.back()));
    const auto [br, bc] = batch.shape;
    CHECK(l.tile_rows == (l.total_q + br - 1) / br);
    CHECK(l.tile_cols == (l.total_k + bc - 1) / bc);
    CHECK(l.tile_count == l.tile_rows * l.tile_cols);
    CHECK(l.words_per_tile == (br * bc + 63) / 64);

    example::Storage out(l);
    std::fill(out.words.begin(), out.words.end(), ~uint64_t{0});
    std::fill(out.tiles.begin(), out.tiles.end(), Tile{TileKind::FULL_UNMASKED, 1});
    const auto built = build(batch, out.buffers());
    CHECK(built.status == Status::ok);
    CHECK(built.layout.mask_words == l.mask_words);
    CHECK(out.cu_q == oracle.cu_q);
    CHECK(out.cu_k == oracle.cu_k);
    CHECK(out.positions == oracle.positions);
    CHECK(out.slots == oracle.slots);

    size_t partial = 0;
    for (size_t tr = 0; tr < l.tile_rows; ++tr) {
        for (size_t tc = 0; tc < l.tile_cols; ++tc) {
            const Tile tile = out.tiles[tr * l.tile_cols + tc];
            const size_t rows = std::min(br, l.total_q - tr * br);
            const size_t cols = std::min(bc, l.total_k - tc * bc);
            size_t visible = 0;
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    visible += oracle.dense[(tr * br + r) * l.total_k + tc * bc + c];
                }
            }
            if (visible == 0) {
                CHECK(tile.kind == TileKind::SKIP_ALL_MASKED);
            } else if (visible == rows * cols) {
                CHECK(tile.kind == TileKind::FULL_UNMASKED);
            } else {
                CHECK(tile.kind == TileKind::PARTIAL_MASKED);
                CHECK(tile.word_offset == partial * l.words_per_tile);
                CHECK(tile.word_offset + l.words_per_tile <= out.words.size());
                ++partial;
                // Also check all padding at the edges and end of the last word.
                for (size_t bit = 0; bit < 64 * l.words_per_tile; ++bit) {
                    const auto r = bit / bc;
                    const auto c = bit % bc;
                    const bool expected = r < rows && c < cols &&
                        oracle.dense[(tr * br + r) * l.total_k + tc * bc + c];
                    const auto word = out.words[tile.word_offset + bit / 64];
                    CHECK(((word >> (bit % 64)) & 1U) == expected);
                }
            }
        }
    }
    CHECK(l.partial_tiles == partial);
    CHECK(l.mask_words == partial * l.words_per_tile);
}

void cases() {
    const std::array<int32_t, 12> pages{9, 1, 5, 18, 4, 3, 17, 42, 0, 32, 21, 7};
    const std::array<DocumentStart, 5> docs{{{6, 1}, {13, 2}, {17, 2}, {31, 1}, {65, 3}}};
    const auto one = [&](Sequence seq, TileShape shape) {
        compare({std::span{&seq, 1}, 16, shape});
    };
    compare({{}, 16});
    one({0, 0, 0, 0, 0, {}}, {16, 16});
    one({73, 0, 9, 0, 0, pages}, {4, 4});
    one({0, 131, 0, 0, 0, pages}, {64, 64});      // Causal and clipped corners
    one({39, 47, 4, 0, 0, pages}, {16, 16});      // Chunk straddling pages
    one({8, 109, 2, 71, 0, pages}, {9, 67});      // Prefix ends in chunk
    one({99, 15, 2, 230, 0, pages}, {8, 64});     // Prefix longer than current K
    one({75, 97, 4, 0, 22, pages}, {64, 16});     // Sliding window
    one({7, 76, 1, 0, 1, pages}, {1, 1});         // Only self, no partial masks
    one({0, 80, 0, 80, 0, pages, docs}, {96, 96}); // All documents in one tile
    one({10, 77, 0, 51, 7, pages, docs}, {16, 19});
    one({71, 1, 0, 0, 0, pages, docs}, {64, 64}); // Document changes inside cache
    const Sequence mixed[]{
        {81, 1, 42, 0, 16, pages},
        {13, 31, 42, 0, 0, pages},
        {0, 0, 5, 0, 0, {}},
        {11, 0, 7, 0, 0, pages},
        {0, 81, 8, 17, 0, pages, docs},
        {147, 1, 9, 0, 0, pages},
        {0, 5, 10, 12, 3, pages}
    };
    for (auto shape : {TileShape{64, 64}, TileShape{16, 16}, TileShape{3, 5},
                       TileShape{8, 128}, TileShape{1, 7}}) {
        compare({mixed, 16, shape});
    }

    // The 3x3 causal triangle is rows 001, 011, 111 in increasing bit order.
    const Sequence small[]{{0, 3, 0, 0, 0, pages}};
    const Batch triangle{small, 16, {3, 3}};
    example::Storage out(measure(triangle).layout);
    CHECK(build(triangle, out.buffers()).status == Status::ok);
    CHECK(out.words.size() == 1 && out.words[0] == 0b111011001);
}

void validation() {
    const int32_t pages[]{2, 4, -1};
    const Sequence seqs[]{{2, 5, 0, 0, 0, pages}};
    const Batch good{seqs, 4, {3, 4}};
    const auto sizing = build(good, {});
    CHECK(sizing.status == Status::insufficient_storage);
    CHECK(sizing.layout.mask_words > 0);
    auto extra = sizing.layout;
    ++extra.cu_size;
    ++extra.total_q;
    ++extra.tile_count;
    ++extra.mask_words;
    example::Storage out(extra);
    const auto unchanged = [&] {
        for (auto x : out.cu_q) CHECK(x == 0);
        for (auto x : out.cu_k) CHECK(x == 0);
        for (auto x : out.positions) CHECK(x == 0);
        for (auto x : out.slots) CHECK(x == 0);
        for (auto x : out.words) CHECK(x == 0);
        for (auto tile : out.tiles) CHECK(tile.kind == TileKind::SKIP_ALL_MASKED);
    };
    for (int i = 0; i < 6; ++i) {
        auto b = out.buffers();
        switch (i) {
        case 0: b.cu_seqlens_q = b.cu_seqlens_q.first(extra.cu_size - 2); break;
        case 1: b.cu_seqlens_k = b.cu_seqlens_k.first(extra.cu_size - 2); break;
        case 2: b.position_ids = b.position_ids.first(extra.total_q - 2); break;
        case 3: b.slot_mapping = b.slot_mapping.first(extra.total_q - 2); break;
        case 4: b.tiles = b.tiles.first(extra.tile_count - 2); break;
        case 5: b.mask_words = b.mask_words.first(extra.mask_words - 2); break;
        }
        CHECK(build(good, b).status == Status::insufficient_storage);
        unchanged();
    }
    const auto invalid = [&](Batch b, Status error = Status::invalid_argument) {
        CHECK(measure(b).status == error);
        CHECK(build(b, out.buffers()).status == error);
        unchanged();
    };
    const auto bad_seq = [&](Sequence seq, Status error = Status::invalid_argument) {
        invalid({std::span{&seq, 1}, 4}, error);
    };
    invalid({seqs, 0});
    invalid({seqs, -1});
    invalid({seqs, 4, {0, 1}});
    invalid({seqs, 4, {1, 0}});
    bad_seq({-1, 1, 0, 0, 0, pages});
    bad_seq({0, -1, 0, 0, 0, pages});
    bad_seq({0, 1, 0, -1, 0, pages});
    bad_seq({0, 1, 0, 0, -1, pages});
    bad_seq({0, 9, 0, 0, 0, pages}, Status::invalid_block_table);
    bad_seq({6, 7, 0, 0, 0, pages}, Status::invalid_block_table);
    for (int32_t pos : {-1, 0, 1, 2, 7, 8}) {
        const DocumentStart docs[]{{2, 3}, {pos, 4}};
        bad_seq({2, 5, 0, 0, 0, pages, docs});
    }

    constexpr auto limit = std::numeric_limits<int32_t>::max();
    constexpr auto max_size = std::numeric_limits<size_t>::max();
    invalid({seqs, 4, {max_size, 2}}, Status::overflow);
    bad_seq({limit, 1, 0, 0, 0, pages}, Status::overflow);
    const Sequence too_many[]{{limit, 0, 0, 0, 0, pages}, {0, 1, 0, 0, 0, pages}};
    invalid({too_many, limit}, Status::overflow);
    const Sequence big[]{{0, limit, 0, 0, 0, pages}};
    invalid({big, limit, {1, 1}}, Status::overflow);
    invalid({big, limit, {max_size, 1}}, Status::overflow);

    out.cu_q.back() = out.cu_k.back() = out.positions.back() = -1;
    out.slots.back() = -1;
    out.tiles.back() = {TileKind::FULL_UNMASKED, 123};
    out.words.back() = 123;
    CHECK(build(good, out.buffers()).status == Status::ok);
    CHECK(out.cu_q.back() == -1 && out.cu_k.back() == -1 && out.positions.back() == -1);
    CHECK(out.slots.back() == -1 && out.tiles.back().word_offset == 123 && out.words.back() == 123);

    // Maximum-length decode with a large physical page needs just one full tile.
    const int32_t page[]{limit};
    const Sequence large[]{{limit - 1, 1, 0, 0, 0, page}};
    const Batch decode{large, limit, {1, static_cast<size_t>(limit)}};
    example::Storage single(measure(decode).layout);
    CHECK(build(decode, single.buffers()).status == Status::ok);
    CHECK(single.slots[0] == static_cast<std::int64_t>(limit) * limit + limit - 1);
    CHECK(single.tiles[0].kind == TileKind::FULL_UNMASKED && single.words.empty());
}

void fuzz() {
    const auto start = std::chrono::steady_clock::now();
    std::mt19937 rng(0xC0FFEEU);
    const auto pick = [&](int32_t n) {
        return std::uniform_int_distribution<int32_t>(0, n)(rng);
    };
    constexpr std::array<size_t, 14> dims{1, 2, 3, 5, 7, 8, 13, 16, 31, 32, 63, 64, 65, 97};
    const auto dim = [&] { return dims[static_cast<size_t>(pick(13))]; };
    for (trial = 1; trial <= 5000; ++trial) {
        const auto n = static_cast<size_t>(pick(6));
        const auto page_size = 1 + pick(15);
        std::vector<std::vector<int32_t>> pages(n);
        std::vector<std::vector<DocumentStart>> docs(n);
        std::vector<Sequence> seqs(n);
        // Include longer sequences that cross multiple 64-token boundaries.
        const bool long_batch = trial % 10 == 0;
        for (size_t i = 0; i < n; ++i) {
            const int32_t cached = pick(3) ? pick(long_batch ? 192 : 24) : 0;
            const int32_t chunk = pick(3) ? pick(long_batch ? 144 : 19) : 1;
            const int32_t keys = cached + chunk;
            for (int32_t pos = 0; pos < keys; pos += page_size) {
                pages[i].push_back(pick(1'000'000'000));
            }
            if (pick(1)) {
                for (int32_t pos = 1; pos < keys; ++pos) {
                    if (pick(6) == 0) docs[i].push_back({pos, pick(3)});
                }
            }
            seqs[i] = {cached, chunk, pick(3), pick(1) ? pick(keys + 9) : 0,
                       pick(1) ? pick(keys + 1) : 0, pages[i], docs[i]};
        }
        compare({seqs, page_size, {dim(), dim()}});
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::cout << "5000 seeded dense-oracle comparisons in " << elapsed.count() << " s\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view mode{argv[1]};
    if (mode == "cases") cases();
    else if (mode == "validation") validation();
    else if (mode == "fuzz") fuzz();
    else return 2;
    return 0;
}
