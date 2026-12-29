#include <mxfp4/repacker.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

int usage() {
    std::cerr << "Usage: safetensors-i8-mxfp4-repacker [--manifest] [--align64] [--scalar] "
                 "[--verify | --verify-only] INPUT OUTPUT\n";
    return 2;
}

} // namespace

int main(int argc, char** argv) try {
    mxfp4::Options options;
    bool verify = false, verify_only = false;
    int arg = 1;
    for (; arg < argc; ++arg) {
        const std::string_view flag = argv[arg];
        if (flag == "--manifest") options.manifest = true;
        else if (flag == "--align64") options.align_rows = true;
        else if (flag == "--scalar") options.backend = mxfp4::Backend::scalar;
        else if (flag == "--verify") verify = true;
        else if (flag == "--verify-only") verify_only = true;
        else if (flag == "--") { ++arg; break; }
        else if (flag.starts_with('-')) return usage();
        else break;
    }
    if (argc - arg != 2 || (verify && verify_only)) return usage();

    mxfp4::FileReader input(argv[arg]);
    mxfp4::Mxfp4Repacker repacker(input, options);
    const std::filesystem::path path(argv[arg + 1]);
    if (!verify_only) {
        mxfp4::FileWriter writer(path);
        try {
            repacker.repack(writer);
            writer.close();
        } catch (...) {
            // Close the handle before attempting cleanup on Windows.
            try { writer.close(); } catch (...) {}
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
            throw;
        }
    }
    if (verify || verify_only) {
        mxfp4::FileReader result(path);
        repacker.verify(result);
    }
    std::cout << repacker.entries().size() << " tensor pairs, "
              << repacker.output_size() << " bytes"
              << (verify || verify_only ? ", verified\n" : "\n");
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Repacker error: " << error.what() << '\n';
    return 1;
}
