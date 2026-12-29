// SPDX-License-Identifier: MIT
#include "markov_prefetch/trace.hpp"
#include "detail.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <istream>
#include <ostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace markov_prefetch {
namespace {

std::size_t width(const TraceShape& s) {
    return static_cast<std::size_t>(s.tokens) * s.top_k;
}

std::size_t size_for(const TraceShape& s) {
    if (!s.batches || !s.layers || !s.experts || s.experts > 65536 ||
        !s.tokens || s.tokens > 8 || !s.top_k || s.top_k > s.experts)
        throw std::invalid_argument("invalid trace dimensions");
    const auto n = detail::product(detail::product(s.batches, s.layers), width(s));
    if (n > std::vector<Expert>().max_size()) throw std::length_error("trace too large");
    return n;
}

using Fields = std::array<std::uint32_t, 5>;

template<class Visitor>
void read_row(std::istream& input, std::size_t count, Visitor visit) {
    std::string line;
    if (!std::getline(input, line)) throw std::runtime_error("missing CSV row");
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::string_view row(line);
    for (std::size_t i = 0; i < count; ++i) {
        const auto comma = row.find(',');
        const auto field = row.substr(0, comma);
        std::uint32_t value = 0;
        const auto end = field.data() + field.size();
        const auto result = std::from_chars(field.data(), end, value);
        if (result.ec != std::errc{} || result.ptr != end ||
            ((comma == row.npos) != (i + 1 == count)))
            throw std::runtime_error("invalid CSV field or row length");
        visit(i, value);
        if (comma != row.npos) row.remove_prefix(comma + 1);
    }
}

std::uint32_t read_le(std::istream& input, unsigned bytes) {
    std::uint32_t value = 0;
    for (unsigned i = 0; i < bytes; ++i) {
        const auto ch = input.get();
        if (ch == std::char_traits<char>::eof()) throw std::runtime_error("truncated binary trace");
        value |= static_cast<std::uint32_t>(ch) << (8 * i);
    }
    return value;
}

void write_le(std::ostream& output, std::uint32_t value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i)
        output.put(static_cast<char>((value >> (8 * i)) & 0xffu));
}

template<class Values>
void write_row(std::ostream& output, const Values& values) {
    bool first = true;
    for (const auto value : values) {
        if (!first) output.put(',');
        first = false;
        char digits[10];
        const auto result = std::to_chars(digits, digits + sizeof digits, value);
        output.write(digits, result.ptr - digits);
    }
    output.put('\n');
}

} // namespace

Trace::Trace(TraceShape shape, std::vector<Expert> ids) : shape_(shape), ids_(std::move(ids)) {
    if (ids_.size() != size_for(shape)) throw std::invalid_argument("incorrect trace size");
    std::vector<std::uint8_t> seen(shape.experts);
    for (std::size_t i = 0; i < ids_.size(); i += shape.top_k) {
        const Experts token(ids_.data() + i, shape.top_k);
        for (const Expert id : token) {
            if (id >= shape.experts || seen[id]) throw std::invalid_argument("invalid token route");
            seen[id] = 1;
        }
        for (const Expert id : token) seen[id] = 0;
    }
}

Experts Trace::routes(std::uint32_t batch, Layer layer) const {
    if (batch >= shape_.batches || layer >= shape_.layers)
        throw std::out_of_range("invalid trace position");
    const auto index = static_cast<std::size_t>(batch) * shape_.layers + layer;
    return {ids_.data() + index * width(shape_), width(shape_)};
}

Trace read_trace(std::istream& input, TraceFormat format) {
    Fields fields{};
    const bool csv = format == TraceFormat::csv;
    if (csv) {
        read_row(input, fields.size(), [&](std::size_t i, std::uint32_t v) { fields[i] = v; });
    } else {
        char magic[4];
        if (!input.read(magic, 4) || std::string_view(magic, 4) != "MTP1")
            throw std::runtime_error("bad binary trace header");
        for (auto& field : fields) field = read_le(input, 4);
    }
    const TraceShape shape{fields[0], fields[1], fields[2], fields[3], fields[4]};
    const auto n = size_for(shape);
    std::vector<Expert> ids;
    // A short file with a large declared shape must not trigger a large allocation.
    ids.reserve((std::min<std::size_t>)(n, 65536));
    if (csv) {
        while (ids.size() < n) {
            read_row(input, width(shape), [&](std::size_t, std::uint32_t v) {
                if (v >= shape.experts) throw std::runtime_error("CSV expert out of range");
                ids.push_back(static_cast<Expert>(v));
            });
        }
    } else {
        while (ids.size() < n) ids.push_back(static_cast<Expert>(read_le(input, 2)));
    }
    if (input.peek() != std::char_traits<char>::eof() || input.bad())
        throw std::runtime_error("trailing trace data or read error");
    return Trace(shape, std::move(ids));
}

void write_trace(std::ostream& output, TraceFormat format, const Trace& trace) {
    const auto& s = trace.shape();
    const Fields fields{s.batches, s.layers, s.experts, s.tokens, s.top_k};
    const bool csv = format == TraceFormat::csv;
    if (csv) {
        write_row(output, fields);
    } else {
        output.write("MTP1", 4);
        for (const auto field : fields) write_le(output, field, 4);
    }
    for (std::uint32_t b = 0; b < s.batches; ++b) {
        for (Layer l = 0; l < s.layers; ++l) {
            if (csv) write_row(output, trace.routes(b, l));
            else for (const Expert id : trace.routes(b, l)) write_le(output, id, 2);
        }
    }
    if (!output) throw std::runtime_error("trace write failed");
}

Trace generate_trace(TraceShape shape, SyntheticConfig config) {
    if (config.one_step_percent > 100 || config.two_step_percent > 100 - config.one_step_percent)
        throw std::invalid_argument("invalid transition mixture");
    std::vector<Expert> ids(size_for(shape));
    // Integer Zipf(1) weights and explicit range mapping avoid implementation-
    // specific floating point distributions and library-dependent sequences.
    std::mt19937 engine(config.seed);
    const auto draw = [&](std::uint32_t bound) {
        return static_cast<std::uint32_t>((std::uint64_t{engine()} * bound) >> 32);
    };
    std::vector<std::uint32_t> cdf(shape.experts);
    std::uint32_t total = 0;
    for (std::uint32_t i = 0; i < shape.experts; ++i) {
        total += 1000000u / (i + 1);
        cdf[i] = total;
    }
    const auto zipf = [&] {
        return static_cast<std::uint32_t>(std::upper_bound(cdf.begin(), cdf.end(), draw(total)) -
                                          cdf.begin());
    };

    std::vector<std::uint8_t> used(shape.experts);
    const auto stride = width(shape);
    std::size_t pos = 0;
    for (std::uint32_t b = 0; b < shape.batches; ++b) {
        for (Layer l = 0; l < shape.layers; ++l) {
            for (std::uint32_t t = 0; t < shape.tokens; ++t) {
                const auto start = pos;
                for (std::uint32_t k = 0; k < shape.top_k; ++k) {
                    const auto roll = draw(100);
                    std::uint32_t id;
                    if (l && roll < config.one_step_percent) {
                        id = (ids[pos - stride] + 11u * l + 3u) % shape.experts;
                    } else if (l >= 2 && roll < config.one_step_percent + config.two_step_percent) {
                        id = (ids[pos - 2 * stride] + 7u * l + 5u) % shape.experts;
                    } else {
                        id = zipf();
                    }
                    // Bounded resampling even for top_k == experts.
                    for (unsigned tries = 0; used[id] && tries < 8; ++tries) id = zipf();
                    while (used[id]) id = (id + 1) % shape.experts;
                    used[id] = 1;
                    ids[pos++] = static_cast<Expert>(id);
                }
                for (auto i = start; i < pos; ++i) used[ids[i]] = 0;
            }
        }
    }
    return Trace(shape, std::move(ids));
}

namespace {

void run_trace(const Trace& trace, Predictor& predictor, std::span<Scheduler> schedulers) {
    const auto& s = trace.shape();
    if (predictor.config().experts != s.experts || predictor.config().layers != s.layers)
        throw std::invalid_argument("trace and model dimensions disagree");
    for (std::uint32_t b = 0; b < s.batches; ++b) {
        for (Layer l = 0; l < s.layers; ++l) {
            const auto routes = trace.routes(b, l);
            for (auto& scheduler : schedulers) {
                scheduler.begin_layer(l, routes);
                scheduler.schedule(predictor);
            }
            for (unsigned d = 1; d <= 2 && d <= l; ++d) {
                const auto from = trace.routes(b, l - d);
                for (std::size_t i = 0; i < routes.size(); i += s.top_k)
                    predictor.observe(l - d, d, from.subspan(i, s.top_k), routes.subspan(i, s.top_k));
            }
        }
        for (auto& scheduler : schedulers) scheduler.finish_batch();
    }
}

} // namespace

Metrics replay(const Trace& trace, Predictor& predictor, ScheduleConfig config) {
    Scheduler scheduler(predictor, config);
    run_trace(trace, predictor, {&scheduler, 1});
    return scheduler.metrics();
}

std::vector<Evaluation> pareto_sweep(const Trace& trace, ModelConfig model, ScheduleConfig base,
                                     std::span<const double> thresholds,
                                     std::span<const std::uint32_t> budgets) {
    Predictor predictor(model);
    std::vector<Scheduler> schedulers;
    std::vector<Evaluation> results;
    const auto count = detail::product(thresholds.size(), budgets.size());
    if (!count) return results;
    schedulers.reserve(count);
    results.reserve(count);
    for (const auto budget : budgets) {
        for (const double threshold : thresholds) {
            base.max_prefetch_experts_per_layer = budget;
            base.min_prob_threshold = threshold;
            schedulers.emplace_back(predictor, base);
            results.push_back({base, {}, true});
        }
    }
    run_trace(trace, predictor, schedulers);
    for (std::size_t i = 0; i < count; ++i) results[i].metrics = schedulers[i].metrics();
    // Every policy sees the same nonresident demand, so compare hit counts exactly.
    for (auto& point : results) {
        const auto& a = point.metrics;
        for (const auto& other : results) {
            const auto& b = other.metrics;
            if (b.prefetch_hits >= a.prefetch_hits && b.wasted_bytes <= a.wasted_bytes &&
                (b.prefetch_hits > a.prefetch_hits || b.wasted_bytes < a.wasted_bytes)) {
                point.pareto = false;
                break;
            }
        }
    }
    return results;
}

} // namespace markov_prefetch
