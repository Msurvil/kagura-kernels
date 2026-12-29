#include <mxr/repacker.hpp>

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
template<class T>
T number(std::string_view text) {
    T value{};
    const auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument("expected an unsigned decimal integer");
    return value;
}

void describe(const mxr::Header& h) {
    std::cout << "rows=" << h.shape.num_rows << " dim=" << h.shape.row_dim
              << " stride=" << h.row_stride_bytes << " bytes=" << h.file_size()
              << " payload_crc32c=0x" << std::hex << h.payload_crc32c << std::dec << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    const std::string_view command = argc > 1 ? argv[1] : "";
    if (command == "verify" && argc == 3) {
        mxr::FileSource source(argv[2]);
        mxr::RowReader reader(source);
        std::vector<std::byte> scratch(mxr::RowRepacker::default_workspace);
        reader.verify(scratch);
        describe(reader.header());
    } else if (command == "unpack" && argc == 5) {
        describe(mxr::RowRepacker{}.unpack_files(argv[2], argv[3], argv[4]));
    } else if (command == "pack" && argc >= 7) {
        auto mode = mxr::PackMode::replace;
        if (std::string_view{argv[argc - 1]} == "--resume") {
            mode = mxr::PackMode::resumable;
            --argc;
        }
        if (argc != 7 && argc != 8 && argc != 10)
            throw std::invalid_argument("expected rows, dimension, optional alignment and offset pair");
        const mxr::Shape shape{number<std::uint64_t>(argv[5]), number<std::uint32_t>(argv[6])};
        mxr::PackOptions options;
        if (argc >= 8) options.alignment = number<std::uint32_t>(argv[7]);
        const mxr::FileRegion c{argv[2], argc == 10 ? number<std::uint64_t>(argv[8]) : 0};
        const mxr::FileRegion s{argv[3], argc == 10 ? number<std::uint64_t>(argv[9]) : 0};
        const auto result = mxr::RowRepacker{}.pack_files(c, s, argv[4], shape, options, mode);
        std::cout << "reused=" << result.rows_reused << ' ';
        describe(result.header);
    } else {
        std::cerr << "mxr-tool pack CODES SCALES MXR ROWS DIM [ALIGN [CODE_OFFSET SCALE_OFFSET]] [--resume]\n"
                     "mxr-tool unpack MXR CODES SCALES\n"
                     "mxr-tool verify MXR\n";
        return 2;
    }
} catch (const std::exception& e) {
    std::cerr << "mxr-tool: " << e.what() << '\n';
    return 1;
}
