#include <mxr/repacker.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <string>
#include <vector>

namespace {
using namespace mxr;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

struct BenchDir {
    fs::path dir = fs::temp_directory_path() /
                   ("mxr-bench-" + std::to_string(Clock::now().time_since_epoch().count()));
    BenchDir() {
        if (!fs::create_directory(dir)) throw std::runtime_error("temporary path collision");
    }
    ~BenchDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

void generate(const fs::path& path, std::uint64_t size, std::uint32_t state) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    std::vector<char> buffer(1 << 20);
    while (size) {
        const auto length = static_cast<std::size_t>(std::min<std::uint64_t>(size, buffer.size()));
        for (std::size_t i = 0; i < length; ++i) {
            state = state * 1664525u + 1013904223u;
            buffer[i] = static_cast<char>(state >> 24);
        }
        out.write(buffer.data(), static_cast<std::streamsize>(length));
        size -= length;
    }
    out.close();
}

class CountedFile final : public Source {
    FileSource source_;
public:
    mutable std::uint64_t calls = 0;
    explicit CountedFile(const fs::path& path) : source_(path) {}
    std::uint64_t size() const override { return source_.size(); }
    void read_at(std::uint64_t offset, Buffer bytes) const override {
        ++calls;
        source_.read_at(offset, bytes);
    }
};

template<class T>
T positive(std::string_view arg) {
    T value{};
    const auto end = arg.data() + arg.size();
    const auto result = std::from_chars(arg.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value == 0)
        throw std::invalid_argument("expected a positive decimal integer");
    return value;
}

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double median(std::array<double, 3> times) {
    std::sort(times.begin(), times.end());
    return times[1];
}

struct Sample {
    double ns;
    std::uint64_t digest;
};

template<class Fetch>
Sample measure(std::uint64_t probes, std::uint64_t rows, Fetch fetch) {
    std::uint64_t state = 89;
    std::uint64_t sum = 0;
    const auto start = Clock::now();
    for (std::uint64_t i = 0; i < probes; ++i) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        auto row = fetch(state % rows);
        sum = sum * 257 + std::to_integer<unsigned>(row.codes.front());
        sum = sum * 257 + std::to_integer<unsigned>(row.scales.back());
    }
    return {seconds(start) * 1e9 / static_cast<double>(probes), sum};
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 5)
        throw std::invalid_argument("usage: repacker_bench [rows [dim [probes [alignment]]]]");
    const Shape shape{argc > 1 ? positive<std::uint64_t>(argv[1]) : 131072,
                      argc > 2 ? positive<std::uint32_t>(argv[2]) : 1024};
    const auto probes = argc > 3 ? positive<std::uint32_t>(argv[3]) : 100000;
    PackOptions options;
    if (argc > 4) options.alignment = positive<std::uint32_t>(argv[4]);
    const auto h = Header::make(shape, options.alignment);
    RowRepacker engine;
    if (h.row_stride_bytes + h.data_per_row() > engine.workspace_bytes() / 2)
        throw std::invalid_argument("row too wide for benchmark workspace");
    BenchDir tmp;
    const auto codes = tmp.dir / "codes";
    const auto scales = tmp.dir / "scales";
    const auto packed = tmp.dir / "interleaved";
    generate(codes, shape.num_rows * shape.row_dim, 17);
    generate(scales, shape.num_rows * h.scales_per_row(), 42);

    std::array<double, 3> times{}, split_ns{}, packed_ns{};
    for (auto& elapsed : times) {
        const auto start = Clock::now();
        engine.pack_files({codes}, {scales}, packed, shape, options);
        elapsed = seconds(start);
    }
    CountedFile c(codes), s(scales), rows(packed);
    const RowReader reader(rows);
    {
        std::vector<std::byte> scratch(4 << 20);
        reader.verify(scratch);
    }
    std::vector<std::byte> buffer(static_cast<std::size_t>(h.data_per_row()));
    const auto code_buf = Buffer{buffer}.first(shape.row_dim);
    const auto scale_buf = Buffer{buffer}.last(h.scales_per_row());
    auto split = [&] {
        return measure(probes, shape.num_rows, [&](std::uint64_t index) {
            c.read_at(index * shape.row_dim, code_buf);
            s.read_at(index * h.scales_per_row(), scale_buf);
            return RowView{code_buf, scale_buf};
        });
    };
    auto joined = [&] {
        return measure(probes, shape.num_rows, [&](std::uint64_t index) {
            return reader.read_row(index, buffer);
        });
    };

    for (std::size_t i = 0; i < times.size(); ++i) {
        c.calls = s.calls = rows.calls = 0;
        const auto first = i % 2 == 0 ? split() : joined();
        const auto second = i % 2 == 0 ? joined() : split();
        if (first.digest != second.digest || c.calls != probes || s.calls != probes ||
            rows.calls != probes)
            throw std::runtime_error("row digest or I/O count mismatch");
        split_ns[i] = i % 2 == 0 ? first.ns : second.ns;
        packed_ns[i] = i % 2 == 0 ? second.ns : first.ns;
    }

    const auto gb = static_cast<double>(h.data_per_row() * shape.num_rows) / 1e9;
    std::cout << "rows=" << shape.num_rows << " dim=" << shape.row_dim
              << " alignment=" << h.alignment << " stride=" << h.row_stride_bytes
              << " workspace=" << engine.workspace_bytes() << " probes=" << probes
              << " rounds=3 (medians)\n" << std::fixed << std::setprecision(3)
              << "pack=" << median(times) << " s, " << gb / median(times)
              << " GB/s (logical input, includes flush and publish)\n"
              << "split=" << median(split_ns) << " ns/row, " << c.calls + s.calls
              << " reads, " << (c.calls + s.calls) / probes << " reads/row\n"
              << "MXR1=" << median(packed_ns) << " ns/row, " << rows.calls
              << " reads, " << rows.calls / probes << " reads/row\n";
} catch (const std::exception& e) {
    std::cerr << "repacker_bench: " << e.what() << '\n';
    return 1;
}
