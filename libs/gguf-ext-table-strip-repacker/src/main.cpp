#include "gguf/repack.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <optional>

namespace {

namespace fs = std::filesystem;

void usage() {
    std::cout <<
        "Usage: gguf-ext-table-strip-repacker inspect INPUT\n"
        "       gguf-ext-table-strip-repacker [repack] INPUT [OUTPUT] [options]\n"
        "  --exact NAME      strip a literal name (repeatable)\n"
        "  --prefix TEXT     strip names beginning with TEXT\n"
        "  --glob PATTERN    match entire names, '*' matches any substring\n"
        "  --alignment N     output alignment in bytes, e.g. 32 or 4096\n"
        "  --sidecar PATH    write removed tensors to an indexed GGUF\n"
        "  --dry-run         report projected sizes without writing files\n"
        "  --verify          reopen and compare every output byte\n";
}

struct Arguments {
    fs::path input, output, sidecar;
    gguf::Options options;
    gguf::StripFilter filter;
    bool inspect = false, dry = false, verify = false;
};

Arguments parse(int argc, char** argv) {
    Arguments args;
    bool positional = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        auto value = [&]() -> std::string_view {
            if (++i == argc || !argv[i][0]) throw gguf::Error("expected nonempty option value");
            return argv[i];
        };
        if (!positional && flag == "--") positional = true;
        else if (!positional && i == 1 && flag == "repack") continue;
        else if (!positional && ((i == 1 && flag == "inspect") || flag == "--inspect"))
            args.inspect = true;
        else if (!positional && flag == "--dry-run") args.dry = true;
        else if (!positional && flag == "--verify") args.verify = true;
        else if (!positional && flag == "--exact") args.filter.add_exact(value());
        else if (!positional && flag == "--prefix") args.filter.add_prefix(value());
        else if (!positional && flag == "--glob") args.filter.add_glob(value());
        else if (!positional && flag == "--sidecar") args.sidecar = value();
        else if (!positional && flag == "--alignment") {
            const auto arg = value();
            const auto end = arg.data() + arg.size();
            const auto converted = std::from_chars(arg.data(), end, args.options.alignment);
            if (converted.ec != std::errc{} || converted.ptr != end)
                throw gguf::Error("expected integer alignment");
            gguf::aligned(0, args.options.alignment);
        } else if (!positional && flag.starts_with('-')) throw gguf::Error("unknown option");
        else if (args.input.empty()) args.input = flag;
        else if (args.output.empty()) args.output = flag;
        else throw gguf::Error("too many paths");
    }
    if (args.input.empty()) throw gguf::Error("missing input path");
    if (args.inspect && (!args.output.empty() || !args.sidecar.empty() || args.dry || args.verify))
        throw gguf::Error("inspect expects only an input path");
    if (!args.inspect && !args.dry && args.output.empty()) throw gguf::Error("missing output path");
    if (args.verify && args.dry) throw gguf::Error("verification requires writing output");
    return args;
}

void list(const gguf::Input& input) {
    const auto h = gguf::inspect(input);
    std::cout << "version=3 byte_order=" << (h.order == std::endian::little ? "little" : "big")
              << " metadata_count=" << h.metadata_count << " tensor_count=" << h.tensor_count
              << " alignment=" << h.alignment << " data_offset=" << h.data_offset
              << " file_size=" << h.file_size << '\n';
    gguf::Decoder fields(input, h.order, 24);
    std::array<char, gguf::max_key_bytes> key;
    for (std::uint64_t i = 0; i < h.metadata_count; ++i) {
        const auto field = fields.metadata(key);
        std::cout << "key=" << std::quoted(field.key) << " type=" << static_cast<unsigned>(field.type)
                  << " encoded_bytes=" << field.value.size << '\n';
    }
    for (std::uint64_t i = 0; i < h.tensor_count; ++i) {
        const auto t = fields.tensor();
        std::cout << "tensor=" << std::quoted(t.name()) << " type=" << t.type << " shape=";
        for (std::uint32_t j = 0; j < t.rank; ++j)
            std::cout << (j ? "x" : "") << t.dimensions[j];
        std::cout << " offset=" << t.offset << " bytes=" << t.payload_bytes() << '\n';
    }
}

void report(const gguf::Report& r, bool sidecar) {
    std::cout << "kept_tensors=" << r.kept_tensors << " stripped_tensors=" << r.stripped_tensors
              << " bytes_before=" << r.bytes_before << " bytes_after=" << r.bytes_after
              << " saved_ratio=" << std::setprecision(12) << r.saved_ratio;
    if (sidecar) std::cout << " sidecar_bytes=" << r.sidecar_bytes;
    std::cout << '\n';
}

void run(const Arguments& args) {
    const gguf::FileInput input(args.input);
    if (args.inspect) return list(input);
    if (args.dry)
        return report(gguf::dry_run(input, args.filter, args.options), !args.sidecar.empty());

    gguf::FileOutput output(args.output);
    std::optional<gguf::FileOutput> sidecar;
    if (!args.sidecar.empty()) sidecar.emplace(args.sidecar);
    gguf::Repacker worker;
    const auto result = worker.repack(input, output, args.filter, args.options,
                                      sidecar ? &*sidecar : nullptr);
    output.close();
    if (sidecar) sidecar->close();
    if (args.verify) {
        const gguf::FileInput kept(args.output);
        std::optional<gguf::FileInput> index;
        if (sidecar) index.emplace(args.sidecar);
        worker.verify(input, kept, args.filter, args.options, index ? &*index : nullptr);
    }
    output.commit();
    if (sidecar) sidecar->commit();
    report(result, sidecar.has_value());
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1 || std::string_view(argv[1]) == "--help") {
            usage();
            return argc == 1 ? 1 : 0;
        }
        run(parse(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
