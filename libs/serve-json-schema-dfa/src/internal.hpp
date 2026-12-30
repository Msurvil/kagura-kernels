#pragma once

#include <serve_json/dfa.hpp>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace serve_json::detail {

constexpr Index dead = std::numeric_limits<Index>::max();
constexpr Index more = dead - 1;
constexpr Index close_quote = dead - 2;
constexpr Index top = 0x10ffff;
constexpr unsigned impossible = max_depth + 1;

constexpr bool space(unsigned char b) noexcept {
    return b == ' ' || b == '\n' || b == '\r' || b == '\t';
}
constexpr int hex_value(Index c) noexcept {
    if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<int>(c - 'a') + 10;
    if (c >= 'A' && c <= 'F') return static_cast<int>(c - 'A') + 10;
    return -1;
}

struct Edge {
    Index lo, hi, target;
};
struct Row {
    std::vector<Edge> edges;
    Index final = dead;
    Properties reachable{}; // Descendant property IDs in a closed key trie.

    auto first(Index lo) const noexcept {
        return std::lower_bound(edges.begin(), edges.end(), lo,
            [](const Edge& e, Index cp) { return e.hi < cp; });
    }
};
struct Machine {
    std::vector<Row> rows;
    Index step(Index row, Index cp) const noexcept;
    bool intersects(Index row, Index lo, Index hi, const Properties* blocked) const noexcept;
    bool possible(Index row, const Decoder& decoder, const Properties* blocked) const noexcept;
    void insert(std::u32string_view word, Index id, bool key);
};

Machine pattern(std::u32string_view expression);
enum class Kind { any, object, array, string, integer, number, boolean, null_value };
struct Node {
    Kind kind = Kind::any;
    unsigned need{};
    // Without an explicit type, each keyword family applies independently.
    Index object_case{}, array_case{}, string_case{};
    Index extra{}; // Also the item schema for arrays. Node zero accepts any JSON.
    std::vector<Index> properties;
    Properties required{};
    Machine machine;
};
struct Program {
    std::uint64_t id{};
    std::vector<Node> nodes;
    Index root{};
    unsigned need(Index node) const noexcept {
        return node == dead ? impossible : nodes[node].need;
    }
};

struct Runner {
    const Program& p;
    State& s;
    bool step(unsigned char b) noexcept;
    bool consume(std::string_view bytes) noexcept;
private:
    void finish() noexcept;
    bool begin(unsigned char b) noexcept;
    bool string_byte(unsigned char b) noexcept;
    bool has_key() const noexcept;
    bool close(bool object) noexcept;
};

} // namespace serve_json::detail
