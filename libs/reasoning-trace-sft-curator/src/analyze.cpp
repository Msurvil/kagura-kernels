// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>

namespace trace_curator {
namespace {
using View = std::string_view;
using U64 = std::uint64_t;

View trim(View v) {
    while (!v.empty() && static_cast<unsigned char>(v.front()) <= 32) v.remove_prefix(1);
    while (!v.empty() && static_cast<unsigned char>(v.back()) <= 32) v.remove_suffix(1);
    return v;
}

struct Code {
    std::size_t lines = 0, stubs = 0;
    bool unclosed = false;

    void inspect(View body) {
        bool pending_body = false;
        while (!body.empty()) {
            auto end = body.find('\n');
            const auto line = trim(body.substr(0, end));
            if (end == View::npos) body = {};
            else body.remove_prefix(end+1);
            if (line.empty()) continue;
            ++lines;
            bool stub = line.find("TODO") != View::npos || line.find("FIXME") != View::npos ||
                        line.find("NOT_IMPLEMENTED") != View::npos || line == "pass" ||
                        line == "..." || (pending_body && line.front() == '}');
            pending_body = false;
            const auto open = line.rfind('{');
            if (open != View::npos && (open == 0 || line.substr(0, open).find(')') != View::npos)) {
                auto rest = trim(line.substr(open+1));
                if (rest.empty()) pending_body = true;
                else if (rest.front() == '}') stub = true;
            }
            stubs += stub;
        }
    }
    void scan(View v) {
        constexpr View fence = "```";
        for (;;) {
            const auto start = v.find(fence);
            if (start == View::npos) return;
            v.remove_prefix(start+3);
            const auto end = v.find(fence);
            auto body = v.substr(0, end);
            const auto newline = body.find('\n');
            if (newline != View::npos && body.substr(0, newline).find_first_of(" \t{}(") == View::npos)
                body.remove_prefix(newline+1);
            inspect(body);
            if (end == View::npos) {
                unclosed = true;
                return;
            }
            v.remove_prefix(end+3);
        }
    }
};

// Densified one-permutation MinHash. Disjoint ranges of one uniform hash
// replace 64 passes over the same shingles. Rotate to the next occupied range
// for sparse inputs, encoding the rotation so unrelated bins cannot match.
struct Sketch {
    static constexpr auto empty = std::numeric_limits<std::uint32_t>::max();
    Signature& mins;

    explicit Sketch(Signature& sig) : mins(sig) { mins.fill(empty); }
    void offer(U64 h) {
        auto& minimum = mins[h & 63];
        minimum = std::min(minimum, static_cast<std::uint32_t>(h >> 33));
    }
    void finish() {
        const auto original = mins;
        for (unsigned i = 0; i < 64; ++i) {
            if (original[i] != empty) continue;
            for (unsigned d = 1; d < 64; ++d) {
                auto value = original[(i+d) & 63];
                if (value != empty) {
                    mins[i] = 0x80000000u | static_cast<std::uint32_t>(detail::mix((U64(d)<<32) | value));
                    break;
                }
            }
        }
    }
};

struct Shingles {
    static constexpr U64 base = 0x9e3779b185ebca87ULL;
    static constexpr U64 power = base * base * base * base * base;
    U64 window[5]{};
    U64 hash = 0;
    std::size_t length = 0;

    void push(U64 token) {
        auto& old = window[length % 5];
        hash = hash*base + token - power*old;
        old = token;
        ++length;
    }
};

struct Features {
    Sketch sketch;
    Shingles generated;
    std::span<U64> seen;
    std::size_t grams = 0, repeats = 0;
    double worst = 0;
    static double rate(std::size_t n, std::size_t repeated) {
        return n >= 8 ? static_cast<double>(repeated) / static_cast<double>(n) : 0.0;
    }
    bool repeated(U64 h) {
        const auto mask = seen.size()-1;
        auto i = h & mask;
        if (!h) h = 1;
        while (seen[i]) {
            if (seen[i] == h) return true;
            i = (i+1) & mask;
        }
        seen[i] = h;
        return false;
    }

    // Whitespace-delimited tokens, bounded for CJK and unbroken strings.
    // Keep generated text continuous to detect loops spanning short replies.
    void add(View v, bool output) {
        const auto before = grams, previous = repeats;
        Shingles other;
        auto& rolling = output ? generated : other;
        const auto* p = reinterpret_cast<const unsigned char*>(v.data());
        const auto* end = p+v.size();
        while (p < end) {
            if (*p <= 32) { ++p; continue; }
            U64 token = 1;
            const auto* limit = p + std::min<std::ptrdiff_t>(end-p, 16);
            do {
                token = token * 257 + *p++;
            } while (p < limit && *p > 32);
            rolling.push(token);
            if (rolling.length < 5) continue;
            const auto h = detail::mix(rolling.hash);
            sketch.offer(h);
            if (output) {
                ++grams;
                repeats += repeated(h);
            }
        }
        if (rolling.length && rolling.length < 5) sketch.offer(detail::mix(rolling.hash));
        if (output) worst = std::max(worst, rate(grams-before, repeats-previous));
    }
};

} // namespace

void Config::validate() const {
    const auto ratio = [](double v) { return v >= 0 && v <= 1; };
    if (!context_len || !error_streak || !ratio(val_fraction) || !ratio(max_stub_ratio) ||
        !ratio(max_repeat_ratio) || !ratio(similarity) || similarity == 0)
        throw std::invalid_argument("invalid capacity, streak or threshold");
}

Analysis detail::analyze(const Session& session, const Config& config, Scratch& scratch) {
    Analysis out;
    std::size_t bytes = 0, generated_bytes = 0;
    for (const auto& step : session.steps) {
        bytes += step.text.size();
        if (step.role == Role::reasoning || step.role == Role::assistant)
            generated_bytes += step.text.size();
    }
    out.tokens = session.tokens ? session.tokens : (bytes+3)/4 + 4*session.steps.size();

    // At most one token per byte. Keep at least one empty probe slot even
    // when every word is a separate step.
    const auto slots = std::bit_ceil(generated_bytes+1);
    if (scratch.seen.size() < slots) scratch.seen.resize(slots);
    std::fill_n(scratch.seen.begin(), slots, U64{});
    Features features{Sketch(out.signature), {}, {scratch.seen.data(), slots}};
    Code code;
    bool reasoning = false, final_answer = false;
    std::size_t turns = 0, chars = 0, failures = 0;
    for (std::size_t i = 0; i < session.steps.size(); ++i) {
        const auto& step = session.steps[i];
        const auto text = trim(step.text);
        const bool output = step.role == Role::reasoning || step.role == Role::assistant;
        const bool inline_outcome = step.role == Role::tool_call && (step.has_outcome || step.failed)
            && (i+1 == session.steps.size() || session.steps[i+1].role != Role::tool_result);
        if (step.role == Role::tool_result || inline_outcome) {
            failures = step.failed ? failures+1 : 0;
        }
        if (!text.empty() || step.role == Role::tool_call || step.role == Role::tool_result) ++turns;
        final_answer = step.role == Role::assistant && !text.empty() &&
                       !text.ends_with("[truncated]") && !text.ends_with("[TRUNCATED]") &&
                       !text.ends_with("<truncated>");
        if (output && !text.empty()) {
            reasoning |= step.role == Role::reasoning;
            for (unsigned char c : text) chars += (c & 0xc0) != 0x80;
            code.scan(text);
        }
        if (!text.empty()) features.add(text, output);
    }
    features.sketch.finish();
    const double stub = code.lines ? static_cast<double>(code.stubs)/static_cast<double>(code.lines) : 0;
    const double repetition = std::max(features.worst, Features::rate(features.grams, features.repeats));
    auto& reasons = out.degraded_reasons;
    if (!reasoning) reasons.push_back("empty_or_missing_reasoning");
    if (session.truncated || !final_answer || code.unclosed ||
        turns < config.min_turns || chars < config.min_chars)
        reasons.push_back("too_short_or_truncated");
    if (stub > config.max_stub_ratio) reasons.push_back("high_stub_ratio");
    if (repetition > config.max_repeat_ratio) reasons.push_back("repetitive_ngram_loop");
    if (failures >= config.error_streak) reasons.push_back("unrecovered_tool_error_streak");
    out.quality_score = std::max(0.0, 1.0 - 0.2*static_cast<double>(reasons.size())
                                        - 0.1*stub - 0.1*repetition);
    return out;
}

Analysis analyze(const Session& session, const Config& config) {
    config.validate();
    detail::Scratch scratch;
    return detail::analyze(session, config, scratch);
}

} // namespace trace_curator
