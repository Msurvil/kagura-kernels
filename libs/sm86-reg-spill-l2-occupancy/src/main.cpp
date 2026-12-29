// SPDX-License-Identifier: MIT
#include <smocc/ptxas.hpp>
#include <smocc/table.hpp>

#include <array>
#include <charconv>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace {
using namespace smocc;
using View = std::string_view;

constexpr View help =
    "Usage\n"
    "  smocc [options] REGS THREADS SMEM LMEM READ WRITE FLOPS\n"
    "  smocc [options] --ptxas FILE THREADS READ WRITE FLOPS\n"
    "Counts are unsigned decimal integers. Memory quantities are bytes.\n"
    "Options\n"
    "  --arch sm_86|sm_89|sm_120|all    override log target (default sm_86 if absent)\n"
    "  --format json|csv                default json\n"
    "  --ptxas FILE                     read verbose log, use - for stdin\n"
    "  --dynamic-smem N                 add bytes per block to static log usage\n"
    "  --stride-words N                 shared read stride in words (default 1)\n"
    "  --working-set N                  distinct bytes for L2 (default READ + WRITE)\n"
    "  --l2-bytes N                     L2 capacity\n"
    "  --bandwidth N                    device memory bytes/s\n"
    "  --peak-flops N                   peak tensor FLOP/s\n"
    "Exit 0 clean, 1 invalid input or I/O failure, 2 spill violation.\n";

struct Options {
    Format format{Format::json};
    std::optional<Arch> arch;
    bool all{};
    const char* file{};
    std::uint32_t stride{1};
    std::optional<std::uint64_t> dynamic, working_set, l2, bandwidth, peak;
    std::array<View, 7> args{};
    std::size_t count{};
};

template<class T>
bool number(View s, T& x) {
    if (s.empty()) return false;
    const auto end = s.data() + s.size();
    const auto result = std::from_chars(s.data(), end, x);
    return result.ec == std::errc{} && result.ptr == end;
}

bool options(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const View key = argv[i];
        if (!key.starts_with("--")) {
            if (o.count == o.args.size()) return false;
            o.args[o.count++] = key;
            continue;
        }
        if (++i == argc) return false;
        const View arg = argv[i];
        if (key == "--arch") {
            o.all = arg == "all";
            o.arch = parse_arch(arg);
            if (!o.arch && !o.all) return false;
        } else if (key == "--format") {
            if (arg == "csv") o.format = Format::csv;
            else if (arg == "json") o.format = Format::json;
            else return false;
        } else if (key == "--ptxas") {
            if (o.file || arg.empty()) return false;
            o.file = argv[i];
        } else if (key == "--stride-words") {
            if (!number(arg, o.stride)) return false;
        } else {
            std::uint64_t n{};
            if (!number(arg, n)) return false;
            if (key == "--dynamic-smem") o.dynamic = n;
            else if (key == "--working-set") o.working_set = n;
            else if (key == "--l2-bytes") o.l2 = n;
            else if (key == "--bandwidth") o.bandwidth = n;
            else if (key == "--peak-flops") o.peak = n;
            else return false;
        }
    }
    return o.file ? o.count == 4 : o.count == 7 && !o.dynamic;
}

bool read_log(const char* path, std::string& log) {
    std::ifstream file;
    if (View(path) != "-") {
        file.open(path, std::ios::binary);
        if (!file) return false;
    }
    std::istream& input = file.is_open() ? file : std::cin;
    log.assign(std::istreambuf_iterator<char>(input), {});
    return !input.bad();
}

void append(std::vector<Row>& rows, const Options& o, View function, Kernel k, Arch target) {
    const auto add = [&](Arch arch) {
        Device d = preset(arch);
        d.l2_bytes = o.l2.value_or(d.l2_bytes);
        d.bandwidth_bytes_per_s = o.bandwidth.value_or(d.bandwidth_bytes_per_s);
        d.tensor_flops_per_s = o.peak.value_or(d.tensor_flops_per_s);
        rows.push_back({function, k, d});
    };
    if (o.all) {
        for (Arch arch : {Arch::sm_86, Arch::sm_89, Arch::sm_120}) add(arch);
    } else {
        add(o.arch.value_or(target));
    }
}

int run(int argc, char** argv) {
    if (argc == 2 && (View(argv[1]) == "--help" || View(argv[1]) == "-h")) {
        std::cout << help;
        return 0;
    }
    Options o;
    Kernel k;
    if (!options(argc, argv, o) ||
        !number(o.args[o.file ? 0 : 1], k.block_threads) ||
        !number(o.args[o.count - 3], k.read_bytes) ||
        !number(o.args[o.count - 2], k.write_bytes) ||
        !number(o.args[o.count - 1], k.flops) ||
        (!o.file && (!number(o.args[0], k.registers_per_thread) ||
                     !number(o.args[2], k.smem_bytes) || !number(o.args[3], k.lmem_bytes)))) {
        std::cerr << "Invalid arguments.\n" << help;
        return 1;
    }
    k.stride_words = o.stride;
    k.working_set_bytes = o.working_set;
    std::string log;
    std::vector<Row> rows;
    if (o.file) {
        if (!read_log(o.file, log)) {
            std::cerr << "Cannot read " << o.file << '\n';
            return 1;
        }
        PtxasParser parser(log);
        for (;;) {
            Entry entry;
            const auto code = parser.next(entry);
            if (code == ParseCode::end) break;
            if (code != ParseCode::entry) {
                std::cerr << o.file << " line " << parser.line() << " - " << name(code) << '\n';
                return 1;
            }
            auto& kernel = entry.kernel;
            const auto dynamic = o.dynamic.value_or(0);
            if (dynamic > (std::numeric_limits<std::uint64_t>::max)() - kernel.smem_bytes) {
                std::cerr << "Shared memory byte count overflow\n";
                return 1;
            }
            kernel.smem_bytes += dynamic;
            kernel.block_threads = k.block_threads;
            kernel.read_bytes = k.read_bytes;
            kernel.write_bytes = k.write_bytes;
            kernel.flops = k.flops;
            kernel.stride_words = k.stride_words;
            kernel.working_set_bytes = k.working_set_bytes;
            append(rows, o, entry.function, kernel, entry.arch.value_or(Arch::sm_86));
        }
    } else {
        append(rows, o, "kernel", k, Arch::sm_86);
    }
    const auto summary = write_table(std::cout, rows, o.format);
    if (!std::cout.flush() || summary.invalid) return 1;
    return summary.spill_violation ? 2 : 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
