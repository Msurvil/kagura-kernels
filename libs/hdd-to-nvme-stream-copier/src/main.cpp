#include "streamcopy/copier.hpp"

#include <atomic>
#include <csignal>
#include <iostream>
#include <stdexcept>

namespace {
std::atomic_flag interrupted{};

void interrupt(int) { interrupted.test_and_set(); }

bool progress(std::uint64_t completed, std::uint64_t total, void*) {
    std::cerr << '\r' << completed << " / " << total << " bytes saved" << std::flush;
    return !interrupted.test();
}
} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
#else
int main(int argc, char** argv) {
#endif
    namespace fs = std::filesystem;
    using namespace streamcopy;
    try {
        if (argc == 4 && fs::path(argv[1]) == "--verify") {
            const auto expected = parse_digest(fs::path(argv[3]).string());
            const auto actual = hash_file(argv[2]);
            std::cout << hex(actual) << '\n';
            if (actual != expected) throw std::runtime_error("stored file SHA-256 mismatch");
            return 0;
        }
        if ((argc != 3 && argc != 4) || fs::path(argv[1]) == "--verify") {
            std::cerr << "usage: hdd-to-nvme-stream-copier SOURCE DESTINATION [SHA256]\n"
                         "       hdd-to-nvme-stream-copier --verify FILE SHA256\n";
            return 2;
        }
        Options options;
        if (argc == 4) options.expected_sha256 = parse_digest(fs::path(argv[3]).string());
        options.progress = progress;
        std::signal(SIGINT, interrupt);
        const auto result = StreamCopier(options).copy(argv[1], argv[2]);
        std::cerr << (result.published ? "\nPublished\n" : "\nPaused at checkpoint\n");
        std::cout << hex(result.sha256) << '\n';
        return result.published ? 0 : 130;
    } catch (const std::exception& error) {
        std::cerr << "\n" << error.what() << '\n';
        return 1;
    }
}
