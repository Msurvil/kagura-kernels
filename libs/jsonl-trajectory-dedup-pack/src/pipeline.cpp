#include "traj/pipeline.hpp"

#include <cstring>
#include <limits>
#include <stdexcept>

namespace traj {

Stats pack(std::istream& input, ShardWriter& writer, const Redactor& redactor,
           const Limits& limits, DedupConfig config) {
    if (!limits.line_bytes || !limits.tool_bytes ||
        limits.max_turns > std::numeric_limits<std::uint32_t>::max() ||
        limits.max_turns < limits.min_turns)
        throw std::invalid_argument("invalid input limits");
    Deduplicator seen(config);
    Stats stats;
    Parser parser;
    std::string payload;
    auto consume = [&](std::string_view line) {
        ++stats.lines;
        switch (parser.parse(line, limits)) {
        case Reject::malformed: ++stats.malformed; return;
        case Reject::incomplete: ++stats.incomplete; return;
        case Reject::failed: ++stats.failed; return;
        case Reject::too_short: ++stats.too_short; return;
        case Reject::oversized: ++stats.oversized; return;
        case Reject::none: break;
        }
        auto turns = parser.turns();
        auto cleaning = encode(turns, redactor, limits.tool_bytes, payload);
        stats.clamped += cleaning.clamped;
        stats.replacements += cleaning.replacements;
        auto fp = fingerprint(payload);
        switch (seen.check_and_insert(fp)) {
        case Match::exact: ++stats.exact; return;
        case Match::near: ++stats.near; return;
        case Match::distinct: break;
        }
        writer.append(payload, fp.hash, static_cast<std::uint32_t>(turns.size()));
        ++stats.written;
    };

    // Only lines split across blocks need a copy. Once the limit is reached,
    // discard through the next newline without extending the carry buffer.
    std::vector<char> block(256 * 1024);
    std::string carry;
    bool dropping = false;
    auto drop = [&] {
        ++stats.lines;
        ++stats.oversized;
        dropping = false;
    };
    while (true) {
        input.read(block.data(), static_cast<std::streamsize>(block.size()));
        if (input.bad() || (input.fail() && !input.eof())) throw std::runtime_error("input read failed");
        const char* p = block.data();
        const char* end = p + input.gcount();
        stats.bytes += input.gcount();
        while (p != end) {
            auto nl = static_cast<const char*>(std::memchr(p, '\n', end - p));
            auto n = static_cast<std::size_t>((nl ? nl : end) - p);
            if (n > limits.line_bytes - carry.size()) dropping = true;
            if (dropping) {
                if (nl) drop();
            } else if (!nl || !carry.empty()) {
                carry.append(p, n);
                if (nl) consume(carry);
            } else {
                consume({p, n});
            }
            if (!nl) break;
            carry.clear();
            p = nl + 1;
        }
        if (input.eof()) break;
    }
    if (dropping) drop();
    else if (!carry.empty()) consume(carry);
    writer.finish();
    return stats;
}

} // namespace traj
