#include "traj/pipeline.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
using namespace traj;
using View = std::string_view;

constexpr auto usage = R"(Usage:
  traj_pack pack INPUT.jsonl OUTPUT.tpk [options]   (use - for stdin)
  traj_pack verify SHARD.tpk
  traj_pack unpack SHARD.tpk [zero-based-record-number]
Options:
  --min-turns N    --min-bytes N    --max-turns N
  --line-bytes N   --tool-bytes N
  --window N       --hamming 0..64  --jaccard 0..1
  --no-defaults    --literal TEXT   --prefix TEXT   --pattern EXPR
)";

template<class T>
T number(View s) {
    T value{};
    const auto end = s.data() + s.size();
    auto [pos, ec] = std::from_chars(s.data(), end, value);
    if (ec != std::errc{} || pos != end) throw std::invalid_argument("invalid numeric argument");
    return value;
}

void print_json(std::span<const TurnView> turns) {
    constexpr char hex[] = "0123456789abcdef";
    std::cout << "{\"messages\":[";
    bool first = true;
    for (auto [role, text] : turns) {
        if (!first) std::cout << ',';
        first = false;
        std::cout << "{\"role\":\"" << role_name(role) << "\",\"content\":\"";
        for (unsigned char c : text) {
            if (c < 32) std::cout << "\\u00" << hex[c >> 4] << hex[c & 15];
            else {
                if (c == '\\' || c == '"') std::cout << '\\';
                std::cout << static_cast<char>(c);
            }
        }
        std::cout << "\"}";
    }
    std::cout << "]}\n";
}

int run_pack(int argc, char** argv) {
    Limits limits;
    DedupConfig config;
    bool defaults = true;
    std::vector<std::pair<View, View>> rules;
    for (int i = 4; i < argc; ++i) {
        View arg = argv[i];
        if (arg == "--no-defaults") {
            defaults = false;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("missing option value");
        View value = argv[i];
        if (arg == "--min-turns") limits.min_turns = number<std::size_t>(value);
        else if (arg == "--min-bytes") limits.min_bytes = number<std::size_t>(value);
        else if (arg == "--max-turns") limits.max_turns = number<std::size_t>(value);
        else if (arg == "--line-bytes") limits.line_bytes = number<std::size_t>(value);
        else if (arg == "--tool-bytes") limits.tool_bytes = number<std::size_t>(value);
        else if (arg == "--window") config.window = number<std::size_t>(value);
        else if (arg == "--hamming") config.hamming = number<unsigned>(value);
        else if (arg == "--jaccard") config.jaccard = number<double>(value);
        else if (arg == "--literal" || arg == "--prefix" || arg == "--pattern")
            rules.emplace_back(arg, value);
        else throw std::invalid_argument("unknown option");
    }
    Redactor redactor(defaults);
    for (auto [kind, value] : rules) {
        if (kind == "--literal") redactor.literal(std::string(value));
        else if (kind == "--prefix") redactor.prefix(std::string(value));
        else redactor.pattern(value);
    }
    std::ifstream file;
    std::istream* input = &std::cin;
    if (View(argv[2]) != "-") {
        file.open(argv[2], std::ios::binary);
        if (!file) throw std::runtime_error("cannot open input");
        input = &file;
    }
#ifdef _WIN32
    else _setmode(_fileno(stdin), _O_BINARY);
#endif
    std::filesystem::path output(argv[3]);
    if (std::filesystem::exists(std::filesystem::symlink_status(output)))
        throw std::runtime_error("output already exists");
    Stats s;
    try {
        ShardWriter writer(output);
        s = pack(*input, writer, redactor, limits, config);
    } catch (...) {
        std::error_code ec;
        std::filesystem::remove(output, ec);
        throw;
    }
    std::cerr << "bytes=" << s.bytes << " lines=" << s.lines << " written=" << s.written
              << " malformed=" << s.malformed << " incomplete=" << s.incomplete
              << " failed=" << s.failed << " short=" << s.too_short
              << " oversized=" << s.oversized << " exact=" << s.exact << " near=" << s.near
              << " replacements=" << s.replacements << " clamped=" << s.clamped << '\n';
    return 0;
}

int run(int argc, char** argv) {
    if (argc == 2 && View(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    if (argc >= 4 && View(argv[1]) == "pack") return run_pack(argc, argv);
    if (argc >= 3) {
        bool unpack = View(argv[1]) == "unpack";
        if ((unpack && argc <= 4) || (View(argv[1]) == "verify" && argc == 3)) {
            ShardReader reader(argv[2]);
            if (argc == 4) {
                print_json(reader.read(number<std::uint64_t>(argv[3])));
            } else {
                for (std::uint64_t i = 0; i < reader.size(); ++i) {
                    auto turns = reader.read(i);
                    if (unpack) print_json(turns);
                }
            }
            if (!unpack) std::cout << "verified=" << reader.size() << '\n';
            std::cout.flush();
            if (!std::cout) throw std::runtime_error("output write failed");
            return 0;
        }
    }
    std::cerr << usage;
    return 2;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "traj_pack: " << e.what() << '\n';
        return 1;
    }
}
