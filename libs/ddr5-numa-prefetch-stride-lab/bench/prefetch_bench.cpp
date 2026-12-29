#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

#include "ddr5/tuner.hpp"

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace {

using namespace ddr5;

std::vector<unsigned> available_cpus() {
    std::vector<unsigned> cpus;
#if defined(_WIN32)
    DWORD_PTR process = 0, system = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &process, &system))
        throw std::runtime_error("cannot read process CPU mask");
    for (unsigned i = 0; i < sizeof(process) * 8; ++i)
        if (process & (DWORD_PTR{1} << i)) cpus.push_back(i);
#elif defined(__linux__)
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed))
        throw std::runtime_error("cannot read process CPU mask");
    for (unsigned i = 0; i < CPU_SETSIZE; ++i)
        if (CPU_ISSET(i, &allowed)) cpus.push_back(i);
#endif
    return cpus;
}

void pin(unsigned cpu) {
#if defined(_WIN32)
    if (!SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu))
        throw std::runtime_error("cannot pin Windows worker");
#elif defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask))
        throw std::runtime_error("cannot pin Linux worker");
#else
    (void)cpu;
    throw std::runtime_error("pinning unsupported");
#endif
}

struct Options {
    PrefetchSweepConfig config;
    std::vector<std::size_t> threads{1};
    bool pinned = true;
    std::string csv, json;
};

std::size_t number(std::string_view value) {
    std::size_t n = 0;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || n == 0)
        throw std::invalid_argument("expected a positive integer");
    return n;
}

std::vector<std::size_t> list(std::string_view arg) {
    std::vector<std::size_t> values;
    for (;;) {
        const auto comma = arg.find(',');
        values.push_back(number(arg.substr(0, comma)));
        if (comma == arg.npos) return values;
        arg.remove_prefix(comma + 1);
    }
}

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--no-pin") {
            o.pinned = false;
            continue;
        }
        if (++i >= argc || !*argv[i]) throw std::invalid_argument("missing argument");
        const std::string_view value = argv[i];
        if (key == "--csv") o.csv = value;
        else if (key == "--json") o.json = value;
        else if (key == "--threads") o.threads = list(value);
        else if (key == "--samples") o.config.samples = number(value);
        else if (key == "--min-bytes") o.config.min_sample_bytes = number(value);
        else if (key == "--row-bytes") o.config.row_bytes = number(value);
        else if (key == "--sizes") {
            const auto sizes = list(value);
            if (sizes.size() != 4) throw std::invalid_argument("expected four tier sizes");
            for (std::size_t j = 0; j < sizes.size(); ++j) o.config.working_sets[j].bytes = sizes[j];
        } else throw std::invalid_argument("unknown option " + std::string(key));
    }
    if (!o.csv.empty() && o.csv == o.json) throw std::invalid_argument("choose separate output paths");
    return o;
}

const char* name(Hint h) {
    switch (h) {
    case Hint::T0: return "T0";
    case Hint::T1: return "T1";
    case Hint::T2: return "T2";
    case Hint::NTA: return "NTA";
    default: return "NONE";
    }
}

const char* name(Pattern p) {
    switch (p) {
    case Pattern::stream: return "stream";
    case Pattern::columns: return "columns";
    default: return "indirect";
    }
}

const char* name(Tier t) {
    switch (t) {
    case Tier::L1: return "L1";
    case Tier::L2: return "L2";
    case Tier::L3: return "L3";
    default: return "DRAM";
    }
}

void open(std::ofstream& out, const std::string& path) {
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out << std::setprecision(12);
}

// The CLI always uses the full grid, so the model choice has a measured score.
void report(std::size_t count, const SweepResult& r, std::ofstream& csv, std::ofstream& json,
            bool first) {
    const auto pattern = name(r.pattern);
    const auto tier = name(r.working_set.tier);
    const auto bytes = r.working_set.bytes;
    const auto best = r.best.choice;
    const auto model = r.prediction.initial;
    const auto predicted_ns = r.predicted_ns_per_line.value();
    const auto ratio = predicted_ns / r.best.ns_per_line;
    const auto gbps = r.best.gb_per_second();

    std::cout << std::setw(7) << count << std::setw(6) << tier << std::setw(11) << bytes
              << std::setw(11) << pattern << std::setw(10) << gbps << std::setw(10)
              << r.best.ns_per_line << std::setw(7) << name(best.hint) << '/' << std::left
              << std::setw(3) << best.distance_lines << std::right << std::setw(7)
              << name(model.hint) << '/' << std::left << std::setw(3) << model.distance_lines
              << std::right << std::setw(10) << ratio << '\n';
    if (csv.is_open()) {
        csv << count << ',' << tier << ',' << bytes << ',' << pattern << ',' << gbps << ','
            << r.best.ns_per_line << ',' << name(best.hint) << ',' << best.distance_lines << ','
            << name(model.hint) << ',' << model.distance_lines << ',' << predicted_ns << ','
            << ratio << '\n';
    }
    if (json.is_open()) {
        if (!first) json << ",\n";
        json << "  {\"threads\":" << count << ",\"tier\":\"" << tier << "\",\"bytes\":" << bytes
             << ",\"pattern\":\"" << pattern << "\",\"gb_per_s\":" << gbps
             << ",\"ns_per_line\":" << r.best.ns_per_line << ",\"hint\":\"" << name(best.hint)
             << "\",\"distance_lines\":" << best.distance_lines << ",\"model_hint\":\""
             << name(model.hint) << "\",\"model_distance_lines\":" << model.distance_lines
             << ",\"model_ns_per_line\":" << predicted_ns << ",\"model_over_best\":" << ratio << '}';
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "prefetch_bench [--threads 1,2,4] [--no-pin] [--samples N] [--min-bytes N]\n"
                     "               [--row-bytes N] [--sizes L1,L2,L3,DRAM] [--csv FILE] [--json FILE]\n"
                     "Sizes are bytes per worker and must be multiples of 64. Default is one pinned worker.\n";
        return 0;
    }
    const auto options = parse(argc, argv);
    const PrefetchAutotuner tuner(options.config);
    const auto cpus = options.pinned ? available_cpus() : std::vector<unsigned>{};
    for (auto count : options.threads)
        if (options.pinned && count > cpus.size())
            throw std::invalid_argument("too few available CPUs for pinning (try --no-pin)");

    std::ofstream csv, json;
    if (!options.csv.empty()) {
        open(csv, options.csv);
        csv << "threads,tier,bytes,pattern,gb_per_s,ns_per_line,hint,distance_lines,"
               "model_hint,model_distance_lines,model_ns_per_line,model_over_best\n";
    }
    if (!options.json.empty()) {
        open(json, options.json);
        json << "[\n";
    }

    std::cout << "Dispatch " << (avx2_available() ? "AVX2" : "scalar")
              << " | pinning " << (options.pinned ? "on" : "off")
              << " | median of " << options.config.samples << " | " << options.config.row_bytes
              << " bytes/row\n"
              << "threads  tier      bytes    pattern      GB/s   ns/line       best      model   M/best\n"
              << std::fixed << std::setprecision(3);
    bool first = true;
    for (auto count : options.threads) {
        Workers workers{count, {}};
        if (options.pinned) workers.setup = [&](std::size_t i) { pin(cpus[i]); };
        for (const auto& result : tuner.sweep(workers)) {
            report(count, result, csv, json, first);
            first = false;
        }
        std::cout.flush();
    }
    if (csv.is_open()) csv.close();
    if (json.is_open()) {
        json << "\n]\n";
        json.close();
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "prefetch_bench error: " << e.what() << '\n';
    return 1;
}
