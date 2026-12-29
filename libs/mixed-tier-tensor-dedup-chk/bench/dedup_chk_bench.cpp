#include "dedup_chk/verify.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace dedup_chk;
using Clock = std::chrono::steady_clock;

constexpr std::size_t archive_count = 3;
constexpr std::array<std::string_view, 4> names{
    "blk.0.dense.weight", "blk.0.down_proj.weight", "blk.0.gate_proj.weight", "blk.0.up_proj.weight"};
constexpr std::uint64_t tensor_bytes = (4096ULL * 32768 / 256) * 144; // Q4_K
constexpr auto total = archive_count * names.size() * tensor_bytes;
constexpr std::size_t repetitions = 3;
constexpr std::size_t chunk = Verifier::chunk_size;
static_assert(tensor_bytes % chunk == 0);

struct ScratchDirectory {
    std::filesystem::path path;
    ScratchDirectory() {
        path = std::filesystem::temp_directory_path()
             / ("dedup-chk-bench-" + std::to_string(Clock::now().time_since_epoch().count()));
        if (!std::filesystem::create_directory(path)) {
            throw std::runtime_error("cannot create temporary directory");
        }
    }
    ~ScratchDirectory() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void generate(const std::filesystem::path& path, std::size_t archive) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    const auto field = [&](std::uint64_t value, int width = 8) {
        for (int i = 0; i < width; ++i) {
            out.put(static_cast<char>(value & 255));
            value >>= 8;
        }
    };
    out.write("GGUF", 4);
    field(3, 4);
    field(names.size());
    field(0);
    for (std::size_t i = 0; i < names.size(); ++i) {
        field(names[i].size());
        out.write(names[i].data(), static_cast<std::streamsize>(names[i].size()));
        field(2, 4);
        field(4096);
        field(32768);
        field(12, 4);
        field(i * tensor_bytes);
    }
    while (static_cast<std::streamoff>(out.tellp()) % 32 != 0) {
        out.put('\0');
    }

    std::array<char, chunk> block;
    for (std::size_t i = 0; i < names.size(); ++i) {
        // Dense and gate match everywhere. Down differs in every archive.
        // Only archives one and two share up.
        const auto variant = i == 1 ? archive : (i == 3 && archive != 0 ? 1u : 0u);
        auto state = static_cast<std::uint32_t>(100 + 10 * i + variant);
        for (std::uint64_t pos = 0; pos < tensor_bytes; pos += chunk) {
            for (auto& value : block) {
                state = state * 1664525u + 1013904223u;
                value = static_cast<char>(state >> 24);
            }
            out.write(block.data(), static_cast<std::streamsize>(block.size()));
        }
    }
    out.close();
}

struct Inspector final : Sink {
    std::array<std::uint64_t, archive_count * names.size()> fast{};
    std::array<Sha256::Digest, archive_count * names.size()> sha{};
    std::size_t references = 0;

    void shared(const Reference& ref) override {
        const auto found = std::find(names.begin(), names.end(), ref.name);
        if (found == names.end()) {
            throw std::runtime_error("unexpected reference");
        }
        const auto i = static_cast<std::size_t>(found - names.begin());
        for (const auto loc : {ref.primary, ref.secondary}) {
            const auto index = loc.archive * names.size() + i;
            if (fast.at(index) != ref.fast_hash || sha.at(index) != ref.sha256) {
                throw std::runtime_error("reference differs from independent hash pass");
            }
        }
        ++references;
    }
};

template<class F>
void measure(std::string_view label, F task) {
    std::array<double, repetitions> times;
    for (auto& seconds : times) {
        const auto start = Clock::now();
        task();
        seconds = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(times.begin(), times.end());
    const auto median = times[times.size() / 2];
    std::cout << label << "  " << total / 1e9 / median << " GB/s  "
              << median * 1000 << " ms\n" << std::flush;
}

} // namespace

int main() try {
    ScratchDirectory dir;
    std::vector<Archive> inputs;
    inputs.reserve(archive_count);
    for (std::size_t i = 0; i < archive_count; ++i) {
        const auto path = dir.path / (std::to_string(i) + ".gguf");
        generate(path, i);
        inputs.emplace_back(path);
    }
    Verifier verifier(inputs.size());
    Inspector inspector;
    std::array<std::byte, chunk> buffer;
    std::cout << std::fixed << std::setprecision(3)
              << "3 x 288 MiB GGUF, median of " << repetitions
              << ", logical input " << total << " bytes\n";
    measure("XXH64 ", [&] {
        std::size_t i = 0;
        for (auto& input : inputs) {
            for (const auto& tensor : input.tensors()) {
                inspector.fast.at(i++) = verifier.fast_hash(input, tensor);
            }
        }
    });
    measure("SHA256", [&] {
        std::size_t i = 0;
        for (auto& input : inputs) {
            for (const auto& tensor : input.tensors()) {
                Sha256 sha;
                for (std::uint64_t pos = 0; pos < tensor.byte_length; pos += chunk) {
                    input.read_at(tensor.offset + pos, buffer);
                    sha.update(buffer);
                }
                inspector.sha.at(i++) = sha.digest();
            }
        }
    });
    Stats stats;
    measure("verify", [&] {
        inspector.references = 0;
        stats = verifier.verify(inputs, inspector);
        if (stats.total_bytes != total || stats.duplicate_bytes != 5 * tensor_bytes
            || stats.shared_tensors != 5 || stats.unique_tensors != 7
            || stats.differences != 4 || inspector.references != 5) {
            throw std::runtime_error("incorrect benchmark savings or differences");
        }
    });
    std::cout << "shared_tensors=" << stats.shared_tensors << " unique_tensors=" << stats.unique_tensors
              << " duplicate_bytes=" << stats.duplicate_bytes << " dedup_ratio=" << stats.dedup_ratio() << '\n';
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
