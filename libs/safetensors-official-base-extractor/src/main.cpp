#include <base_extractor/extractor.hpp>

#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace base_extractor;
constexpr char usage[] =
    "Usage: safetensors-official-base-extractor [options] SOURCE DEST\n"
    "       safetensors-official-base-extractor --verify DEST\n"
    "Options (repeatable, exclusions win, patterns match full names):\n"
    "  --include-prefix TEXT    --exclude-prefix TEXT\n"
    "  --include GLOB           --exclude GLOB          (* and ?)\n"
    "  --include-regex REGEX    --exclude-regex REGEX   (ECMAScript)\n"
    "  --resume   Check completed shards and restore missing or truncated ones\n";

Statistics run(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--verify") return verify(argv[2]);
    Options options;
    std::vector<std::string> paths;
    bool positional = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (positional || !arg.starts_with('-')) {
            paths.emplace_back(arg);
        } else if (arg == "--") {
            positional = true;
        } else if (arg == "--resume") {
            options.resume = true;
        } else {
            auto& group = arg.starts_with("--include") ? options.include : options.exclude;
            if (i + 1 == argc) throw std::invalid_argument(usage);
            if (arg == "--include" || arg == "--exclude") group.globs.emplace_back(argv[++i]);
            else if (arg == "--include-prefix" || arg == "--exclude-prefix") group.prefixes.emplace_back(argv[++i]);
            else if (arg == "--include-regex" || arg == "--exclude-regex") group.regexes.emplace_back(argv[++i]);
            else throw std::invalid_argument(usage);
        }
    }
    if (paths.size() != 2) throw std::invalid_argument(usage);
    return extract(paths[0], paths[1], options);
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    try {
        const auto result = run(argc, argv);
        std::cout << "copied=" << result.copied << " repacked=" << result.repacked
                  << " dropped=" << result.dropped << " verified=" << result.verified
                  << " tensors=" << result.tensors << " payload_bytes=" << result.payload_bytes
                  << " written_bytes=" << result.written_bytes
                  << " peak_buffer_bytes=" << result.peak_buffer_bytes << '\n';
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
