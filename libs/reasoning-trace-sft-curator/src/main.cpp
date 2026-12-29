// SPDX-License-Identifier: MIT
#include "trace_curator/curator.hpp"

#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace trace_curator;

void usage() {
    std::cout << "Usage: reasoning-trace-sft-curator INPUT.jsonl|- OUTPUT_DIR [options]\n"
              << "  --context-len N   --val-fraction F   --seed N   --hash xxh3|sha256\n"
              << "  --min-turns N     --min-chars N      --error-streak N\n"
              << "  --max-stub-ratio F   --max-repeat-ratio F   --similarity F\n";
}

template<class T> void number(std::string_view value, T& dest) {
    const auto end = value.data()+value.size();
    const auto [ptr, ec] = std::from_chars(value.data(), end, dest);
    if (ec != std::errc{} || ptr != end) throw std::invalid_argument("expected numeric option value");
}

Config options(int argc, char** argv) {
    Config c;
    for (int i = 3; i < argc; i += 2) {
        if (i+1 >= argc) throw std::invalid_argument("missing option value");
        const std::string_view key = argv[i], value = argv[i+1];
        if (key == "--context-len") number(value, c.context_len);
        else if (key == "--val-fraction") number(value, c.val_fraction);
        else if (key == "--seed") number(value, c.seed);
        else if (key == "--min-turns") number(value, c.min_turns);
        else if (key == "--min-chars") number(value, c.min_chars);
        else if (key == "--error-streak") number(value, c.error_streak);
        else if (key == "--max-stub-ratio") number(value, c.max_stub_ratio);
        else if (key == "--max-repeat-ratio") number(value, c.max_repeat_ratio);
        else if (key == "--similarity") number(value, c.similarity);
        else if (key == "--hash" && value == "sha256") c.hash = ExactHash::sha256;
        else if (key == "--hash" && value == "xxh3") c.hash = ExactHash::xxh3;
        else throw std::invalid_argument("unknown option or hash algorithm");
    }
    return c;
}
} // namespace

int main(int argc, char** argv) try {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    if (argc == 2 && std::string_view(argv[1]) == "--help") { usage(); return 0; }
    if (argc < 3) { usage(); return 2; }
    const auto c = options(argc, argv);
    std::ifstream file;
    const bool stdin_input = std::string_view(argv[1]) == "-";
    if (!stdin_input) {
        file.open(argv[1], std::ios::binary);
        if (!file) throw std::runtime_error("cannot open input");
    }
    const auto s = trace_curator::curate(stdin_input ? std::cin : file, argv[2], c);
    std::cout << "lines=" << s.lines << " malformed=" << s.malformed
              << " quarantined=" << s.quarantined << " oversize=" << s.oversize
              << " exact=" << s.exact << " near=" << s.near_duplicates
              << " estimated=" << s.estimated << " train=" << s.train_sessions
              << " val=" << s.val_sessions << " bins=" << s.train_bins+s.val_bins
              << " packed_tokens=" << s.packed_tokens << " utilization=" << s.utilization << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "curator: " << e.what() << '\n';
    return 1;
}
