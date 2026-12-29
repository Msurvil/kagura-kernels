// SPDX-License-Identifier: MIT
#include "trace_curator/curator.hpp"

#include <charconv>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct Temporary {
    fs::path root;
    Temporary() : root(fs::temp_directory_path() /
        ("trace-bench-" + std::to_string(Clock::now().time_since_epoch().count()))) {
        if (!fs::create_directory(root)) throw std::runtime_error("temporary directory collision");
    }
    ~Temporary() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
};

std::string passage(std::mt19937& rng, bool short_trace) {
    constexpr std::string_view words[] = {
        "read","the","input","byte","range","record","then","verify","a","valid","state",
        "for","the","next","file","when","an","index","changes","each","path","can","use",
        "the","result","to","compute","offsets","while","checking","that","data","remains",
        "available","and","write","another","buffer","after","all","tests","pass","so","each",
        "value","is","stable","on","disk","until","the","last","step","of","this","example",
        "returns","from","our","function","with","no","errors","or","warnings","in","release"
    };
    std::string body;
    body.reserve(12000);
    const auto count = short_trace ? 150 + rng() % 350 : 900 + rng() % 1100;
    for (unsigned i = 0; i < count; ++i) {
        body += words[rng() % std::size(words)];
        body += i%22 == 21 ? ". " : " ";
    }
    return body;
}

void corpus(const fs::path& path, std::size_t count, bool mixed) {
    std::mt19937 rng(1234);
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary);
    std::string last;
    for (std::size_t i = 0; i < count; ++i) {
        const auto kind = i%40;
        if (kind == 1) { out << last << '\n'; continue; }
        if (kind == 2) {
            last.insert(last.find("All checks"), "Rechecked. ");
            out << last << '\n';
            continue;
        }
        const auto repo = (i/40 + i%40) % 24;
        last = "{\"id\":" + std::to_string(i) + ",\"repo\":\"repo-" + std::to_string(repo)
             + "\",\"topic\":\"topic-" + std::to_string(repo%3)
             + "\",\"messages\":[{\"role\":\"user\",\"content\":\"Review the latest parser change.\"},"
               "{\"role\":\"assistant\",\"reasoning\":\"";
        if (kind == 3) last += " ";
        else if (kind == 4) {
            for (int k = 0; k < 100; ++k) last += "retry the previous step again ";
        } else last += passage(rng, mixed && i%6 == 0);
        last += "\",\"tool_calls\":[{\"name\":\"build\"}]},"
                "{\"role\":\"tool\",\"content\":\"log\",\"success\":";
        last += kind == 5 ? "false},{\"role\":\"tool_call\",\"name\":\"retry\"},"
                            "{\"role\":\"tool_result\",\"is_error\":true" : "true";
        last += "},{\"role\":\"assistant\",\"content\":\"All checks completed, including "
                "quoted strings, numeric conversions, and nested object parsing.";
        if (kind == 6) last += "\\n```cpp\\nvoid work() {}\\n// TODO\\n```";
        last += kind == 7 ? "\",\"finish_reason\":\"length\"}]}" : "\"}]}";
        out << last << '\n';
    }
    out.close();
}
} // namespace

int main(int argc, char** argv) try {
    std::size_t count = 16000;
    const bool mixed = argc < 3 || std::string_view(argv[2]) != "long";
    if (argc > 1) {
        std::string_view arg(argv[1]);
        const auto end = arg.data()+arg.size();
        auto [p, ec] = std::from_chars(arg.data(), end, count);
        if (argc > 3 || (argc == 3 && mixed) || p != end || ec != std::errc{} || !count || count%40)
            throw std::invalid_argument("usage: bench_trace_curator [positive multiple of 40] [long]");
    }
    Temporary work;
    const auto path = work.root/"input.jsonl";
    corpus(path, count, mixed);
    const auto bytes = fs::file_size(path);
    const auto start = Clock::now();
    std::ifstream input(path, std::ios::binary);
    const auto s = trace_curator::curate(input, work.root/"out");
    const auto seconds = std::chrono::duration<double>(Clock::now()-start).count();
    const auto mb = static_cast<double>(bytes)/1e6;
    std::cout << std::fixed << std::setprecision(2)
              << "single-thread file-to-file: " << mb << " MB in " << seconds << " s, "
              << mb/seconds << " MB/s\n"
              << "lines=" << s.lines << " train=" << s.train_sessions << " val=" << s.val_sessions
              << " quarantined=" << s.quarantined << " malformed=" << s.malformed
              << " exact=" << s.exact << " near=" << s.near_duplicates
              << " utilization=" << s.utilization*100 << "%\n";
    if (s.lines != count || s.quarantined != count/8 || s.exact != count/40 ||
        s.near_duplicates != count/40 || s.train_sessions+s.val_sessions != count/40*33)
        throw std::runtime_error("unexpected routing counts");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
