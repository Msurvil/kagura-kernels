#include "loadgen/loadgen.hpp"
#include "json.hpp"

#include <algorithm>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace loadgen {
namespace {

using Samples = std::vector<double>;

Distribution distribution(Samples& sorted) {
    if (sorted.empty()) return {};
    std::sort(sorted.begin(), sorted.end());
    const auto n = sorted.size();
    // Nearest rank ceil(n * p / 100) - 1, expressed without multiplying n.
    return {n, sorted[(n - 1) / 2], sorted[n - 1 - n / 100]};
}

double ms(Nanoseconds ns) {
    return std::chrono::duration<double, std::milli>(ns).count();
}

double tpot(const Stream& stream) {
    const auto& tokens = stream.tokens;
    return ms(tokens.back().offset - tokens.front().offset) / static_cast<double>(tokens.size() - 1);
}

// A strict prefix differs at the first missing event. A transport failure has no parity result.
std::optional<std::size_t> mismatch(const Stream& solo, const Stream& other) {
    if (!solo.ok() || !other.ok()) return {};
    const auto& a = solo.tokens;
    const auto& b = other.tokens;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
        if (a[i].text != b[i].text) return i;
    if (a.size() != b.size()) return std::min(a.size(), b.size());
    return {};
}

bool equal(const Stream& solo, const Stream& other) {
    return solo.ok() && other.ok() && !mismatch(solo, other);
}

template<class T>
void number(std::ostream& out, std::optional<T> value) {
    if (value) out << *value;
    else out << "null";
}

void write_distribution(std::ostream& out, const Distribution& d) {
    out << "{\"samples\":" << d.samples << ",\"p50\":";
    number(out, d.p50_ms);
    out << ",\"p99\":";
    number(out, d.p99_ms);
    out << '}';
}

void write_stream(std::ostream& out, const Stream& s, const Stream& solo) {
    out << "{\"ok\":" << s.ok() << ",\"matches_solo\":" << equal(solo, s)
        << ",\"first_mismatch\":";
    number(out, mismatch(solo, s));
    out << ",\"error\":" << (s.ok() ? "null" : json::quote(s.error.empty() ? "empty stream" : s.error))
        << ",\"elapsed_ns\":" << s.elapsed.count() << ",\"tokens\":" << s.tokens.size()
        << ",\"ttft_ms\":";
    if (s.ok()) out << ms(s.tokens.front().offset);
    else out << "null";
    out << ",\"tpot_ms\":";
    if (s.ok() && s.tokens.size() > 1) out << tpot(s);
    else out << "null";
    out << ",\"token_offsets_ns\":[";
    for (std::size_t i = 0; i < s.tokens.size(); ++i) {
        if (i) out << ',';
        out << s.tokens[i].offset.count();
    }
    out << "]}";
}

void describe_failure(std::ostream& out, const std::string& label, const Stream& s,
                      const Stream& solo) {
    if (!s.ok()) out << label << " failed (" << (s.error.empty() ? "empty stream" : s.error) << ")\n";
    else if (auto i = mismatch(solo, s)) out << label << " differs at token " << *i << " (zero-based)\n";
}

} // namespace

Metrics summarize(const Batch& batch) {
    Metrics metrics;
    Samples first, per_token, intervals;
    Nanoseconds cpu{};
    metrics.requests = batch.streams.size();
    for (const auto& stream : batch.streams) {
        cpu += stream.client_cpu;
        if (!stream.ok()) continue;
        ++metrics.completed;
        const auto& tokens = stream.tokens;
        metrics.tokens += tokens.size();
        first.push_back(ms(tokens.front().offset));
        if (tokens.size() == 1) continue;
        per_token.push_back(tpot(stream));
        for (std::size_t i = 1; i < tokens.size(); ++i)
            intervals.push_back(ms(tokens[i].offset - tokens[i - 1].offset));
    }
    metrics.ttft = distribution(first);
    metrics.tpot = distribution(per_token);
    metrics.itl = distribution(intervals);
    const double seconds = std::chrono::duration<double>(batch.elapsed).count();
    if (seconds > 0) {
        metrics.requests_per_second = static_cast<double>(metrics.completed) / seconds;
        metrics.tokens_per_second = static_cast<double>(metrics.tokens) / seconds;
    }
    if (metrics.requests) {
        metrics.client_cpu_us = std::chrono::duration<double, std::micro>(cpu).count() /
                                static_cast<double>(metrics.requests);
    }
    return metrics;
}

bool Report::repeat_equal() const { return equal(solo, repeat); }

bool Report::batch_equal() const {
    return concurrency && batch.streams.size() >= concurrency && batch.streams.size() % concurrency == 0 &&
        std::all_of(batch.streams.begin(), batch.streams.end(),
                    [&](const Stream& s) { return equal(solo, s); });
}

std::string Report::json() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::boolalpha << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "{\"passed\":" << passed() << ",\"temperature\":0,\"concurrency\":" << concurrency
        << ",\"batches\":" << (concurrency ? batch.streams.size() / concurrency : 0)
        << ",\"repeat_equal\":" << repeat_equal() << ",\"batch_equal\":" << batch_equal()
        << ",\"solo\":";
    write_stream(out, solo, solo);
    out << ",\"repeat\":";
    write_stream(out, repeat, solo);
    out << ",\"batch\":[";
    for (std::size_t i = 0; i < batch.streams.size(); ++i) {
        if (i) out << ',';
        write_stream(out, batch.streams[i], solo);
    }
    const auto m = summarize(batch);
    out << "],\"metrics\":{\"requests\":" << m.requests << ",\"completed\":" << m.completed
        << ",\"tokens\":" << m.tokens << ",\"elapsed_ns\":" << batch.elapsed.count()
        << ",\"requests_per_second\":" << m.requests_per_second
        << ",\"tokens_per_second\":" << m.tokens_per_second
        << ",\"client_cpu_us\":" << m.client_cpu_us << ",\"ttft_ms\":";
    write_distribution(out, m.ttft);
    out << ",\"tpot_ms\":";
    write_distribution(out, m.tpot);
    out << ",\"itl_ms\":";
    write_distribution(out, m.itl);
    out << "}}";
    return out.str();
}

std::string Report::summary() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    const auto m = summarize(batch);
    out << (passed() ? "PASS" : "FAIL") << "  Solo == Repeat " << (repeat_equal() ? "yes" : "no")
        << "  Solo == C=" << concurrency << ' ' << (batch_equal() ? "yes" : "no") << '\n'
        << std::fixed << std::setprecision(3)
        << "Batch " << m.completed << '/' << m.requests << " complete  "
        << m.requests_per_second << " requests/s  " << m.tokens_per_second << " tokens/s\n";
    auto row = [&](const char* label, const Distribution& d) {
        out << label << " (ms)  ";
        if (d.samples) out << "P50 " << *d.p50_ms << "  P99 " << *d.p99_ms;
        else out << "n/a";
        out << "  n=" << d.samples << '\n';
    };
    row("TTFT", m.ttft);
    row("TPOT", m.tpot);
    row("ITL ", m.itl);
    describe_failure(out, "Solo", solo, solo);
    describe_failure(out, "Repeat", repeat, solo);
    for (std::size_t i = 0; i < batch.streams.size(); ++i)
        describe_failure(out, "Batch[" + std::to_string(i) + "]", batch.streams[i], solo);
    return out.str();
}

} // namespace loadgen
