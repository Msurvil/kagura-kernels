#include "traj/pipeline.hpp"

#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace traj;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Scratch {
    fs::path dir = "bench-" + std::to_string(Clock::now().time_since_epoch().count());
    Scratch() {
        if (!fs::create_directory(dir)) throw std::runtime_error("cannot create benchmark directory");
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

unsigned parse(std::string_view arg) {
    unsigned n;
    auto [p, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), n);
    if (ec != std::errc{} || p != arg.data() + arg.size() || !n || n > 4096)
        throw std::invalid_argument("arguments must be in 1..4096");
    return n;
}

// Deterministic synthetic coding sessions. Repeated JSON structure, code,
// escaped newlines and test logs exercise the same paths as ordinary input.
std::string session(std::uint64_t i, unsigned cases) {
    auto id = std::to_string(i);
    std::string s = R"({"messages":[{"role":"user","content":"Add tests for the block reader in module_)" + id +
        R"(.cpp and check /home/<USER>/workspace for missing coverage."},)"
        R"({"role":"assistant","content":"I will test partial reads, boundary offsets and recovery after invalid data."},)"
        R"({"role":"tool_call","content":"run_tests reader_)" + id +
        R"(","id":"check"},{"role":"tool_result","tool_call_id":"check","content":")";
    std::string code;
    for (unsigned k = 0; k < cases; ++k) {
        auto value = std::to_string((i * 104729 + k * 7919) % 10000019);
        auto test = "block_" + id + "_" + std::to_string(k);
        s += "PASS reader_tests/" + test + " bytes=" + value +
             " expected=" + value + " elapsed_us=" + std::to_string((i + k) % 500) + "\\n";
        code += "    auto " + test + " = reader.read_at(" + value + ", " +
                std::to_string(k + 1) + ");\\n    check_size(" + test + ", " +
                std::to_string(k + 1) + ");\\n";
    }
    return s + R"("},{"role":"assistant","content":"The tests passed. The added cases are:\n)" +
           code + R"("}]})" + '\n';
}

void benchmark(unsigned mib, unsigned cases) {
    Scratch scratch;
    auto source = scratch.dir / "synthetic.jsonl";
    auto target = scratch.dir / "packed.tpk";
    std::uint64_t lines = 0, bytes = 0;
    {
        std::ofstream file;
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(source, std::ios::binary);
        while (bytes < std::uint64_t(mib) * 1024 * 1024) {
            auto line = session(lines++, cases);
            bytes += line.size();
            file << line;
        }
        file.close();
    }

    auto start = Clock::now();
    std::ifstream input(source, std::ios::binary);
    ShardWriter writer(target);
    auto stats = pack(input, writer, Redactor{});
    auto seconds = std::chrono::duration<double>(Clock::now() - start).count();

    ShardReader reader(target);
    if (bytes != stats.bytes || lines != stats.lines || stats.written != reader.size() ||
        lines != stats.written + stats.near || stats.replacements != lines ||
        stats.written * 100 < lines * 95)
        throw std::runtime_error("unexpected counts, wrote=" + std::to_string(stats.written) +
                                 " lines=" + std::to_string(stats.lines) +
                                 " malformed=" + std::to_string(stats.malformed) +
                                 " near=" + std::to_string(stats.near) +
                                 " replacements=" + std::to_string(stats.replacements));
    for (std::uint64_t i = 0; i < reader.size(); ++i)
        if (reader.read(i).size() != 5) throw std::runtime_error("bad benchmark record");
    std::cout << "input_bytes=" << bytes << " output_bytes=" << fs::file_size(target)
              << " lines=" << lines << " written=" << stats.written
              << " near=" << stats.near << " replacements=" << stats.replacements
              << " cases=" << cases << " seconds=" << std::fixed << std::setprecision(4)
              << seconds << " MB/s=" << std::setprecision(1) << static_cast<double>(bytes) / 1e6 / seconds << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 3) throw std::invalid_argument("usage: bench_traj_pack [MiB] [cases-per-session]");
        benchmark(argc > 1 ? parse(argv[1]) : 64, argc > 2 ? parse(argv[2]) : 24);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "benchmark: " << e.what() << '\n';
        return 1;
    }
}
