#include "gsv/verifier.hpp"

#include <fstream>
#include <iostream>

namespace {

int usage(std::ostream& out) {
    out << "Usage: gguf-verify [--sector] [--companion PATH] [--check MANIFEST] PATH\n"
           "Each PATH is a single GGUF or a directory containing one shard set.\n"
           "Without --check, write a digest manifest to standard output.\n";
    return 2;
}

} // namespace

int main(int argc, char** argv) try {
    gsv::Options options;
    std::filesystem::path primary, companion, expected;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help") {
            usage(std::cout);
            return 0;
        } else if (arg == "--sector") {
            options.strict_sectors = true;
        } else if (arg == "--companion" || arg == "--check") {
            auto& path = arg == "--companion" ? companion : expected;
            if (!path.empty() || ++i == argc || argv[i][0] == '\0') {
                return usage(std::cerr);
            }
            path = argv[i];
        } else if (arg.starts_with("-") || !primary.empty()) {
            return usage(std::cerr);
        } else {
            primary = argv[i];
        }
    }
    if (primary.empty()) {
        return usage(std::cerr);
    }

    std::ifstream manifest;
    if (!expected.empty()) {
        manifest.open(expected, std::ios::binary);
        if (!manifest) {
            throw gsv::Error(gsv::Code::io, "cannot read manifest " + expected.string());
        }
    }
    const auto report = gsv::verify(primary, options);
    std::optional<gsv::Report> other;
    if (!companion.empty()) {
        other = gsv::verify(companion, options);
        gsv::check_topology(report.archive, other->archive);
    }
    const auto* second = other ? &*other : nullptr;
    if (expected.empty()) {
        gsv::write_manifest(std::cout, report, second);
        std::cout.flush();
        return std::cout ? 0 : 1;
    }
    gsv::check_manifest(manifest, report, second);
    std::cout << "Verified all shards and tensors.\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "gguf-verify: " << e.what() << '\n';
    return 1;
}
