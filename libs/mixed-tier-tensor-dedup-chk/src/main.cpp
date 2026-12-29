#include "dedup_chk/verify.hpp"

#include <exception>
#include <iomanip>
#include <iostream>

namespace {

using namespace dedup_chk;

void hex_byte(unsigned char value) {
    constexpr char digits[] = "0123456789abcdef";
    std::cout << digits[value >> 4] << digits[value & 15];
}

void write_name(std::string_view name) {
    for (const char c : name) {
        const auto value = static_cast<unsigned char>(c);
        if (value >= 33 && value <= 126 && c != '%') {
            std::cout << c;
        } else {
            std::cout << '%';
            hex_byte(value);
        }
    }
}

struct TextSink final : Sink {
    void shared(const Reference& ref) override {
        std::cout << "ref\t";
        write_name(ref.name);
        std::cout << '\t' << ref.secondary.archive << '\t' << ref.secondary.offset
                  << '\t' << ref.primary.archive << '\t' << ref.primary.offset
                  << '\t' << ref.byte_length << '\t';
        for (unsigned i = 0; i < 8; ++i) {
            hex_byte(static_cast<unsigned char>(ref.fast_hash >> (56 - 8 * i)));
        }
        std::cout << '\t';
        for (auto b : ref.sha256) {
            hex_byte(std::to_integer<unsigned char>(b));
        }
        std::cout << '\n';
    }

    void different(const Difference& diff) override {
        constexpr std::string_view reasons[]{"missing", "extra", "shape", "dtype", "length", "bytes"};
        std::cout << "diff\t";
        write_name(diff.name);
        std::cout << '\t' << diff.archive << '\t' << reasons[static_cast<unsigned>(diff.reason)] << '\n';
    }
};

} // namespace

#ifdef _MSC_VER
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    const bool help = argc == 2 && std::filesystem::path(argv[1]) == "--help";
    if (argc < 3) {
        (help ? std::cout : std::cerr)
            << "Usage: mixed-tier-tensor-dedup-chk ARCHIVE ARCHIVE [ARCHIVE ...]\n";
        return help ? 0 : 2;
    }
    std::vector<Archive> inputs;
    try {
        std::cout.exceptions(std::ios::badbit | std::ios::failbit);
        inputs.reserve(static_cast<std::size_t>(argc - 1));
        for (int i = 1; i < argc; ++i) {
            inputs.emplace_back(argv[i]);
        }
        Verifier verifier(inputs.size());
        TextSink output;
        const auto stats = verifier.verify(inputs, output);
        std::cout << "shared_tensors\t" << stats.shared_tensors
                  << "\nunique_tensors\t" << stats.unique_tensors
                  << "\ntotal_bytes\t" << stats.total_bytes
                  << "\nduplicate_bytes\t" << stats.duplicate_bytes
                  << "\ndedup_ratio\t" << std::setprecision(17) << stats.dedup_ratio()
                  << "\ndifferences\t" << stats.differences << '\n' << std::flush;
        return stats.differences == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        if (inputs.size() < static_cast<std::size_t>(argc - 1)) {
            std::cerr << "archive " << inputs.size() << ": ";
        }
        std::cerr << error.what() << '\n';
        return 2;
    }
}
