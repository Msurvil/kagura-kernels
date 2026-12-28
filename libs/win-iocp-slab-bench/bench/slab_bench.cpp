// SPDX-License-Identifier: MIT
#include "slab_io/slab_reader.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace slab_io;
using Clock = std::chrono::steady_clock;
using Milliseconds = std::chrono::duration<double, std::milli>;
using Sizes = std::vector<std::size_t>;
constexpr std::size_t mib = 1024 * 1024;

struct Config {
    std::filesystem::path file, output;
    Backend backend = Backend::automatic;
    bool direct = true;
    std::size_t requests = 256;
    std::size_t warmup = 32;
    std::uint64_t seed = 42;
    double compute_ms = 0;
    Sizes sizes, batches, depths, splits, prefetch;
    std::string_view format = "csv";
};

void usage() {
    std::cout << "Usage: slab_bench FILE [options]\n"
                 "  --matrix                 6.6,7.2 MiB x batch 1,2,4 x QD 1,2,4,8 x split 1,2,4\n"
                 "  --backend auto|iocp|pread|io_uring  default auto\n"
                 "  --buffered               disable direct I/O\n"
                 "  --slab-mib LIST | --bytes LIST     default 7 MiB\n"
                 "  --batch-size LIST --qd LIST --sub-split LIST  override individual axes\n"
                 "  --requests N --warmup N --seed N   default 256 reads, 32 warmup, seed 42\n"
                 "  --compute-ms N           also simulate one-layer lookahead with N ms of compute\n"
                 "  --format csv|json|md     stdout format, default csv\n"
                 "  --output PREFIX          also write PREFIX.csv, PREFIX.json and PREFIX.md\n"
                 "  --prefetch LIST          legacy rolling window mode, CSV only, no verification\n";
}

template<class T>
T number(std::string_view token) {
    T value{};
    const auto* end = token.data() + token.size();
    const auto parsed = std::from_chars(token.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("invalid number");
    return value;
}

Sizes list(std::string_view text, bool fractional_mib = false) {
    Sizes values;
    for (;;) {
        const auto comma = text.find(',');
        const auto token = text.substr(0, comma);
        if (fractional_mib) {
            const double bytes = std::round(number<double>(token) * mib);
            if (!(bytes >= 1 && bytes <= 0x7ffff000U - (sector_size - 1)))
                throw std::invalid_argument("invalid slab size");
            values.push_back(static_cast<std::size_t>(bytes));
        } else values.push_back(number<std::size_t>(token));
        if (comma == text.npos) break;
        text.remove_prefix(comma + 1);
    }
    return values;
}

Config parse(int argc, char** argv) {
    Config cfg;
    cfg.file = argv[1];
    bool matrix = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--buffered") { cfg.direct = false; continue; }
        if (key == "--matrix") { matrix = true; continue; }
        if (++i == argc) throw std::invalid_argument("missing option value");
        const std::string_view value = argv[i];
        if (key == "--backend") {
            if (value == "auto") cfg.backend = Backend::automatic;
            else if (value == "pread") cfg.backend = Backend::pread;
            else if (value == "io_uring") cfg.backend = Backend::io_uring;
            else if (value == "iocp") cfg.backend = Backend::iocp;
            else throw std::invalid_argument("unknown backend");
        } else if (key == "--slab-mib" || key == "--bytes") {
            if (!cfg.sizes.empty()) throw std::invalid_argument("specify slab sizes once");
            cfg.sizes = list(value, key == "--slab-mib");
        } else if (key == "--requests") cfg.requests = number<std::size_t>(value);
        else if (key == "--warmup") cfg.warmup = number<std::size_t>(value);
        else if (key == "--seed") cfg.seed = number<std::uint64_t>(value);
        else if (key == "--batch-size") cfg.batches = list(value);
        else if (key == "--qd") cfg.depths = list(value);
        else if (key == "--sub-split") cfg.splits = list(value);
        else if (key == "--compute-ms") cfg.compute_ms = number<double>(value);
        else if (key == "--prefetch") cfg.prefetch = list(value);
        else if (key == "--format") cfg.format = value;
        else if (key == "--output") cfg.output = value;
        else throw std::invalid_argument("unknown option");
    }
    if (cfg.format != "csv" && cfg.format != "json" && cfg.format != "md")
        throw std::invalid_argument("unknown format");
    if (!cfg.requests || !std::isfinite(cfg.compute_ms) || cfg.compute_ms < 0)
        throw std::invalid_argument("invalid requests or compute time");
    if (!cfg.prefetch.empty() && (matrix || !cfg.batches.empty() || !cfg.splits.empty() ||
        cfg.compute_ms > 0 || cfg.format != "csv" || !cfg.output.empty()))
        throw std::invalid_argument("--prefetch selects legacy streaming CSV only");
    if (cfg.sizes.empty()) cfg.sizes = matrix ? list("6.6,7.2", true) : Sizes{7 * mib};
    if (cfg.batches.empty()) cfg.batches = matrix ? Sizes{1, 2, 4} : Sizes{1};
    if (cfg.depths.empty()) cfg.depths = cfg.prefetch.empty() ? Sizes{1, 2, 4, 8} : Sizes{1, 2, 4, 8, 16};
    if (cfg.splits.empty()) cfg.splits = matrix ? Sizes{1, 2, 4} : Sizes{1};
    for (auto n : cfg.sizes)
        if (!n || n > 0x7ffff000U - (sector_size - 1) ||
            std::max(cfg.requests, cfg.warmup) > std::numeric_limits<std::uint64_t>::max() / n)
            throw std::invalid_argument("invalid slab size or byte count overflow");
    for (auto n : cfg.depths)
        if (!n || n > max_queue_depth) throw std::invalid_argument("invalid QD");
    for (auto n : cfg.batches)
        if (!n) throw std::invalid_argument("invalid batch size");
    for (auto n : cfg.splits)
        if (n != 1 && n != 2 && n != 4) throw std::invalid_argument("invalid sub_split");
    return cfg;
}

std::string_view name(Backend backend) {
    switch (backend) {
    case Backend::pread: return "pread";
    case Backend::io_uring: return "io_uring";
    case Backend::iocp: return "iocp";
    default: throw std::logic_error("unknown file backend");
    }
}

std::vector<ReadReq> sequence(std::size_t count, std::size_t size,
                              std::uint64_t file_size, std::mt19937_64& rng) {
    std::uniform_int_distribution<std::uint64_t> offset(0, file_size - size);
    std::vector<ReadReq> requests(count);
    for (std::size_t i = 0; i < count; ++i) requests[i] = {i, offset(rng), size};
    return requests;
}

struct Percentiles { double p50, p95, p99; };

Percentiles summarize(std::vector<double>& samples) {
    std::ranges::sort(samples);
    const auto rank = [&](std::size_t p) {
        const auto n = samples.size();
        return samples[n / 100 * p + (n % 100 * p + 99) / 100 - 1];
    };
    return {rank(50), rank(95), rank(99)};
}

// Retain the phase-one rolling-window microbenchmark for --prefetch.
struct Metrics {
    double seconds;
    double p50_us, p95_us, p99_us;
};

Metrics stream(SlabReader& reader, std::span<const ReadReq> requests) {
    if (requests.empty()) return {};
    std::vector<Clock::time_point> start(requests.size());
    std::vector<double> latency(requests.size());
    std::size_t submitted = 0, completed = 0;
    const auto begin = Clock::now();
    while (completed < requests.size()) {
        const auto n = std::min(reader.available(), requests.size() - submitted);
        if (n) {
            const auto sent = Clock::now();
            if (reader.submit_batch(requests.subspan(submitted, n)) != n)
                throw std::logic_error("unexpected backpressure");
            std::fill_n(start.data() + submitted, n, sent);
            submitted += n;
        }

        auto result = reader.wait_one();
        if (!result) throw std::logic_error("missing completion");
        do {
            const auto end = Clock::now();
            if (result->error()) throw std::system_error(result->error(), "read");
            const auto id = static_cast<std::size_t>(result->request().id);
            latency[id] = std::chrono::duration<double, std::micro>(end - start[id]).count();
            ++completed;
            result = reader.poll_completed();
        } while (result);
    }
    const auto elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
    const auto p = summarize(latency);
    return {elapsed, p.p50, p.p95, p.p99};
}

void rolling(const Config& cfg, std::size_t bytes, std::span<const ReadReq> warmup,
             std::span<const ReadReq> requests) {
    for (auto depth : cfg.depths) {
        for (auto extra : cfg.prefetch) {
            if (extra > std::numeric_limits<std::size_t>::max() - depth)
                throw std::invalid_argument("prefetch window overflow");
            SlabReader reader(cfg.file, {depth, bytes, depth + extra, cfg.backend, cfg.direct});
            stream(reader, warmup);
            const auto m = stream(reader, requests);
            const double total = static_cast<double>(bytes) * static_cast<double>(cfg.requests) / mib;
            std::cout << name(reader.backend()) << ','
                      << cfg.direct << ',' << depth << ',' << extra << ',' << bytes << ','
                      << cfg.requests << ',' << cfg.warmup << ',' << cfg.seed << ','
                      << std::fixed << std::setprecision(2) << total / m.seconds << ','
                      << m.p50_us << ',' << m.p95_us << ',' << m.p99_us << '\n' << std::flush;
        }
    }
}

class Reference {
public:
    Reference(const std::filesystem::path& path, std::size_t bytes)
        : file_(path, std::ios::binary), scratch_(bytes) {
        file_.exceptions(std::ios::failbit | std::ios::badbit);
    }

    void verify(const Completion& result, const ReadReq& expected) {
        const auto req = result.request();
        if (req.id != expected.id || req.offset != expected.offset ||
            req.length != expected.length || result.bytes().size() != expected.length)
            throw std::runtime_error("completion metadata mismatch");
        file_.seekg(static_cast<std::streamoff>(req.offset));
        file_.read(scratch_.data(), static_cast<std::streamsize>(req.length));
        if (std::memcmp(result.bytes().data(), scratch_.data(), req.length) != 0)
            throw std::runtime_error("byte mismatch at request " + std::to_string(req.id));
    }
private:
    std::ifstream file_;
    std::vector<char> scratch_;
};

struct Samples {
    std::vector<double> batch, slab;
    double total_ms{}, compute_ms{}, wait_ms{};
    std::uint64_t checked{};
};

Samples measure(SlabReader& reader, Reference& reference, std::span<const ReadReq> requests,
                std::size_t batch_size, double compute_ms) {
    Samples samples;
    samples.slab.reserve(requests.size());
    samples.batch.reserve(requests.size());
    std::vector<Completion> results;
    results.reserve(std::min(batch_size, requests.size()));
    std::vector<bool> seen(requests.size());
    while (!requests.empty()) {
        const auto batch = requests.first(std::min(requests.size(), batch_size));
        const auto start = Clock::now();
        if (reader.submit_batch(batch) != batch.size())
            throw std::logic_error("unexpected backpressure");

        // Layer k+1 is in flight during the CPU work for layer k. Do not
        // poll here: the remaining wait exposes any need for host progress.
        const auto issued = Clock::now();
        if (compute_ms > 0) {
            while (Milliseconds(Clock::now() - issued).count() < compute_ms) {}
        }
        const auto computed = Clock::now();
        auto end = computed;
        for (std::size_t i = 0; i < batch.size(); ++i) {
            auto result = reader.wait_one();
            end = Clock::now();
            if (!result) throw std::logic_error("missing completion");
            if (result->error()) throw std::system_error(result->error(), "read");
            samples.slab.push_back(Milliseconds(end - start).count());
            results.push_back(std::move(*result));
        }
        const double elapsed = Milliseconds(end - start).count();
        samples.batch.push_back(elapsed);
        samples.total_ms += elapsed;
        samples.compute_ms += Milliseconds(computed - issued).count();
        samples.wait_ms += Milliseconds(end - computed).count();

        // Keep the actual timed leases alive for independent buffered
        // comparison. No reference reads or comparisons enter the timings.
        for (const auto& result : results) {
            const auto id = result.request().id;
            const auto index = id - batch.front().id;
            if (index >= batch.size() || seen.at(static_cast<std::size_t>(id)))
                throw std::logic_error("duplicate or unexpected completion");
            seen[static_cast<std::size_t>(id)] = true;
            reference.verify(result, batch[static_cast<std::size_t>(index)]);
            samples.checked += result.bytes().size();
        }
        results.clear();
        requests = requests.subspan(batch.size());
    }
    return samples;
}

struct Row {
    Backend backend;
    std::size_t bytes, batch, qd, split, batches;
    double gb_s, io_ms;
    Percentiles batch_ms, slab_ms;
    std::uint64_t checked, warmup_checked, pipeline_checked{};
    double compute_ms{}, wait_ms{}, step_ms{}, hidden_pct{};
};

Row measure_row(const Config& cfg, Reference& reference, std::span<const ReadReq> warmup,
                std::span<const ReadReq> requests, std::size_t batch, std::size_t qd,
                std::size_t split) {
    const auto bytes = requests.front().length;
    ReaderOptions options{qd, bytes, std::max(batch, qd), cfg.backend, cfg.direct};
    options.sub_split = split;
    SlabReader reader(cfg.file, options);
    const auto warmed = measure(reader, reference, warmup, batch, 0).checked;
    auto io = measure(reader, reference, requests, batch, 0);
    const auto count = static_cast<double>(io.batch.size());
    if (io.total_ms <= 0) throw std::runtime_error("insufficient clock resolution");
    Row row{reader.backend(), bytes, batch, qd, split, io.batch.size(),
            static_cast<double>(io.checked) / (io.total_ms * 1e6), io.total_ms / count,
            summarize(io.batch), summarize(io.slab), io.checked, warmed};
    if (cfg.compute_ms > 0) {
        const auto pipeline = measure(reader, reference, requests, batch, cfg.compute_ms);
        row.pipeline_checked = pipeline.checked;
        row.compute_ms = pipeline.compute_ms / count;
        row.wait_ms = pipeline.wait_ms / count;
        row.step_ms = pipeline.total_ms / count;
        const auto exposed = pipeline.total_ms - pipeline.compute_ms;
        row.hidden_pct = std::clamp(100.0 * (1.0 - exposed / io.total_ms), 0.0, 100.0);
    }
    return row;
}

void markdown(std::ostream& out, const Config& cfg, std::span<const Row> rows) {
    out << "# Slab benchmark\n\n" << name(rows.front().backend)
        << (cfg.direct ? " direct" : " buffered") << ", " << cfg.requests
        << " reads per pass, " << cfg.warmup << " warmup reads, seed " << cfg.seed
        << ". Latencies in ms are p50 / p95 / p99. GB/s uses decimal payload bytes.\n\n";
    if (cfg.compute_ms > 0)
        out << "One-layer prefetch with " << cfg.compute_ms
            << " ms of CPU work per batch. Wait and step are means in ms.\n\n";
    out << "| MiB | Batch | QD | Split | GB/s | Batch ms | Slab ms | Verified bytes |";
    if (cfg.compute_ms > 0) out << " Wait | Step | Hidden % |";
    out << "\n|---:|---:|---:|---:|---:|---:|---:|---:|";
    if (cfg.compute_ms > 0) out << "---:|---:|---:|";
    out << '\n' << std::fixed;
    const auto latency = [&](Percentiles p) {
        out << p.p50 << " / " << p.p95 << " / " << p.p99 << " | ";
    };
    for (const auto& r : rows) {
        out << "| " << std::setprecision(6) << static_cast<double>(r.bytes) / mib << " | "
            << r.batch << " | " << r.qd << " | " << r.split << " | "
            << std::setprecision(3) << r.gb_s << " | ";
        latency(r.batch_ms);
        latency(r.slab_ms);
        out << r.checked << " OK |";
        if (cfg.compute_ms > 0)
            out << ' ' << r.wait_ms << " | " << r.step_ms << " | " << r.hidden_pct << " |";
        out << '\n';
    }
}

void report(std::ostream& out, const Config& cfg, std::span<const Row> rows, std::string_view format) {
    if (format == "md") return markdown(out, cfg, rows);
    const bool json = format == "json";
    out << std::fixed << std::setprecision(6);
    if (json) out << "[\n";
    // Generate the CSV header and JSON keys from the same field list.
    const auto write = [&](const Row& r, bool header) {
        bool first = true;
        if (json) out << "  {";
        const auto field = [&](std::string_view key, auto value) {
            if (!first) out << ',';
            first = false;
            if (header) { out << key; return; }
            if (json) out << '"' << key << "\":";
            // All string values are fixed ASCII identifiers.
            if constexpr (std::is_same_v<decltype(value), std::string_view>) {
                if (json) out << '"';
                out << value;
                if (json) out << '"';
            } else out << value;
        };
        field("backend", name(r.backend));
        field("direct", static_cast<int>(cfg.direct));
        field("slab_bytes", r.bytes);
        field("batch_size", r.batch);
        field("qd", r.qd);
        field("sub_split", r.split);
        field("requests", cfg.requests);
        field("batches", r.batches);
        field("warmup", cfg.warmup);
        field("seed", cfg.seed);
        field("GB_s", r.gb_s);
        field("batch_mean_ms", r.io_ms);
        field("batch_p50_ms", r.batch_ms.p50);
        field("batch_p95_ms", r.batch_ms.p95);
        field("batch_p99_ms", r.batch_ms.p99);
        field("slab_p50_ms", r.slab_ms.p50);
        field("slab_p95_ms", r.slab_ms.p95);
        field("slab_p99_ms", r.slab_ms.p99);
        field("verified_bytes", r.checked);
        field("warmup_verified_bytes", r.warmup_checked);
        field("pipeline_verified_bytes", r.pipeline_checked);
        field("verification", std::string_view("OK"));
        field("compute_target_ms", cfg.compute_ms);
        field("compute_mean_ms", r.compute_ms);
        field("wait_mean_ms", r.wait_ms);
        field("step_mean_ms", r.step_ms);
        field("hidden_pct", r.hidden_pct);
        if (json) out << '}';
    };
    if (!json) { write(rows.front(), true); out << '\n'; }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        write(rows[i], false);
        if (json && i + 1 < rows.size()) out << ',';
        out << '\n';
    }
    if (json) out << "]\n";
}

void benchmark(const Config& cfg) {
    const auto file_size = std::filesystem::file_size(cfg.file);
    if (file_size < *std::ranges::max_element(cfg.sizes))
        throw std::invalid_argument("file smaller than one slab");
    std::vector<Row> rows;
    if (!cfg.prefetch.empty())
        std::cout << "backend,direct,qd,prefetch,slab_bytes,requests,warmup,seed,MiB_s,p50_us,p95_us,p99_us\n";
    for (auto bytes : cfg.sizes) {
        std::mt19937_64 rng(cfg.seed);
        const auto warmup = sequence(cfg.warmup, bytes, file_size, rng);
        const auto requests = sequence(cfg.requests, bytes, file_size, rng);
        if (!cfg.prefetch.empty()) {
            rolling(cfg, bytes, warmup, requests);
            continue;
        }
        Reference reference(cfg.file, bytes);
        for (auto batch : cfg.batches)
            for (auto qd : cfg.depths)
                for (auto split : cfg.splits)
                    rows.push_back(measure_row(cfg, reference, warmup, requests, batch, qd, split));
    }
    if (rows.empty()) return;
    if (!cfg.output.empty()) {
        for (const auto* format : {"csv", "json", "md"}) {
            auto path = cfg.output;
            path += ".";
            path += format;
            if (std::filesystem::exists(path) && std::filesystem::equivalent(cfg.file, path))
                throw std::invalid_argument("output would overwrite input");
            std::ofstream output;
            output.exceptions(std::ios::badbit | std::ios::failbit);
            output.open(path);
            report(output, cfg, rows, format);
            output.close();
        }
    }
    report(std::cout, cfg, rows, cfg.format);
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::string_view(argv[1]) == "--help") {
        usage();
        return argc < 2 ? 1 : 0;
    }
    try {
        benchmark(parse(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "slab_bench: " << e.what() << '\n';
        return 1;
    }
}
