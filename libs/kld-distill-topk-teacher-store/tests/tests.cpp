// SPDX-License-Identifier: MIT
#include "test.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <limits>
#include <numeric>
#include <random>
#include <string_view>

namespace test {
using namespace kld;
namespace fs = std::filesystem;

struct File {
    fs::path path = "test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()) + ".kld";
    ~File() {
        std::error_code ec;
        fs::remove(path, ec);
    }
};

void fp16() {
    for (unsigned i = 0; i <= 65535; ++i) {
        const auto h = static_cast<std::uint16_t>(i);
        if (!std::isnan(from_fp16(h))) CHECK(to_fp16(from_fp16(h)) == h);
    }
    CHECK(to_fp16(-0.0f) == 0x8000);
    CHECK(to_fp16(1.0f) == 0x3c00);
    CHECK(to_fp16(65504.0f) == 0x7bff);
    CHECK(to_fp16(65520.0f) == 0x7c00);
    CHECK(to_fp16(0x1p-25f) == 0);
    CHECK(to_fp16(0x1p-24f) == 1);
    CHECK(to_fp16(1 + 0x1p-11f) == 0x3c00);
    CHECK(to_fp16(1 + 3 * 0x1p-11f) == 0x3c02);
    CHECK(std::isnan(from_fp16(to_fp16(std::numeric_limits<float>::quiet_NaN()))));
    double worst = 0;
    for (int i = -20000; i <= 20000; ++i) {
        const double x = i / 10000.0;
        worst = std::max(worst, std::abs(x - from_fp16(to_fp16(static_cast<float>(x)))));
    }
    std::cout << "max absolute error over [-2,2] " << worst << '\n';
    CHECK(worst < 1e-3);
}

constexpr std::uint32_t big_vocab = 131072;

Record synthetic(std::uint32_t index) {
    static const Record base = make_record(logits(big_vocab, 2.0));
    Record r = base;
    for (std::uint32_t i = 0; i < top_k; ++i)
        r.top[i].token_id = (index + i * 2039) % big_vocab;
    return r;
}

void compression() {
    File file;
    constexpr std::uint32_t n = 1025;
    Writer writer(file.path, big_vocab);
    for (std::uint32_t i = 0; i < n; ++i) writer.append(synthetic(i));
    writer.finish();
    const auto bytes = fs::file_size(file.path);
    CHECK(bytes == 48 + 392 * n + 8);
    const double ratio = 4.0 * big_vocab * n / static_cast<double>(bytes);
    std::cout << "compression including header and CRCs " << ratio << "x\n";
    CHECK(ratio > 500);
}

void conservation() {
    double worst = 0;
    for (auto vocab : {64u, 65u, 100u, 1024u, big_vocab}) {
        const auto teacher = logits(vocab, 0.5);
        const auto r = make_record(teacher);
        double raw = 0, sum = 0;
        for (auto x : teacher) sum += std::exp(static_cast<double>(x));
        CHECK(r.full_logsumexp == static_cast<float>(std::log(sum)));
        for (auto entry : r.top)
            raw += std::exp(static_cast<double>(from_fp16(entry.fp16_logit)) - r.full_logsumexp);
        if (vocab > top_k) {
            CHECK(r.tail_prob == static_cast<float>(std::max(0.0, 1.0 - raw)));
            CHECK(std::abs(raw + r.tail_prob - 1.0) < 1e-5);
        } else {
            CHECK(r.tail_prob == 0);
        }
        for (double t : {0.01, 0.5, 1.0, 2.5, 100.0}) {
            const auto p = probabilities(r, vocab, t);
            if (t == 1) CHECK(p.back() == r.tail_prob);
            for (auto x : p) CHECK(x >= 0 && x <= 1);
            worst = std::max(worst, std::abs(std::accumulate(p.begin(), p.end(), 0.0) - 1));
        }
    }
    // FP16 round-up of a dominant logit can make raw mass exceed 1.
    std::vector<float> peaked(80, -1000);
    peaked[0] = 1.9996f;
    const auto rounded = make_record(peaked);
    CHECK(rounded.tail_prob == 0);
    CHECK(probabilities(rounded, 80)[0] == 1.0);
    std::mt19937 rng(12191);
    for (unsigned trial = 0; trial < 512; ++trial) {
        const auto n = 64u + static_cast<unsigned>(rng() % 1024);
        auto x = logits(n, trial);
        const float scale = std::ldexp(1.0f, static_cast<int>(trial % 24) - 10);
        for (auto& value : x) value *= scale;
        auto r = make_record(x);
        if (trial % 2 == 0) {
            std::shuffle(r.top.begin(), r.top.end(), rng);
            r.tail_prob = residual(r.top, r.full_logsumexp, n);
        }
        for (double t : {1.0, 0.125, 4.0, 10000.0}) {
            const auto p = probabilities(r, n, t);
            for (double v : p) CHECK(v >= 0 && v <= 1);
            CHECK(std::accumulate(p.begin(), p.end(), 0.0) == 1.0);
        }
    }
    std::cout << "maximum mass error " << worst << '\n';
    CHECK(worst == 0);
}

void round_trip() {
    File file;
    std::vector<Record> records;
    for (int i = 0; i < 11; ++i) {
        const auto x = logits(251, i);
        const auto r = make_record(x);
        auto sorted = x;
        std::sort(sorted.begin(), sorted.end(), std::greater<>());
        for (std::size_t j = 0; j < top_k; ++j) {
            CHECK(x[r.top[j].token_id] == sorted[j]);
            CHECK(std::abs(sorted[j] - from_fp16(r.top[j].fp16_logit)) < 1e-3);
        }
        records.push_back(r);
    }
    auto tie = make_record(std::vector<float>(251, 0.0f));
    for (std::uint32_t i = 0; i < top_k; ++i) CHECK(tie.top[i].token_id == i);
    records.push_back(tie);
    Writer writer(file.path, 251, 3);
    writer.append(records);
    CHECK(writer.size() == records.size());
    writer.finish();
    rejects<std::logic_error>([&] { writer.finish(); });
    rejects<std::logic_error>([&] { writer.append(tie); });
    Reader reader(file.path);
    CHECK(reader.vocab() == 251 && reader.size() == records.size() && reader.shard_size() == 3);
    CHECK(reader.slice(0, records.size()) == records);
    reader.verify_all();

    File empty;
    Writer(empty.path, 64).finish();
    Reader zero(empty.path);
    zero.verify_all();
    CHECK(zero.slice(0, 0).empty());
    rejects<std::out_of_range>([&] { zero.at(0); });
}

void validation() {
    File file;
    rejects([&] { Writer bad(file.path, 63); });
    rejects([&] { Writer bad(file.path, 128, 0); });
    rejects([&] { Writer bad(file.path, 128, 65537); });
    const auto good = make_record(logits(256, 1));
    Writer writer(file.path, 256);
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    const auto inf = std::numeric_limits<float>::infinity();
    for (float tail : {nan, inf, -1.0f, 1.1f, std::nextafter(good.tail_prob, 1.0f)}) {
        auto r = good;
        r.tail_prob = tail;
        rejects<std::invalid_argument>([&] { writer.append(r); });
    }
    for (float lse : {nan, inf, -30.0f, 30.0f}) {
        auto r = good;
        r.full_logsumexp = lse;
        rejects<std::invalid_argument>([&] { writer.append(r); });
    }
    auto bad = good;
    bad.top.back() = bad.top.front();
    rejects([&] { writer.append(bad); });
    bad.top.back().token_id = 256;
    rejects([&] { writer.append(bad); });
    bad = good;
    bad.top[0].fp16_logit = to_fp16(nan);
    rejects([&] { writer.append(bad); });
    bad = make_record(std::vector<float>(256, -65504));
    bad.top.front().fp16_logit = to_fp16(0);
    bad.full_logsumexp = -1;
    bad.tail_prob = 0;
    rejects([&] { writer.append(bad); });
    CHECK(writer.size() == 0);
    writer.append(good);
    writer.finish();
    CHECK(Reader(file.path).at(0) == good);
    rejects([&] { make_record(logits(63, 1)); });
    for (float x : {nan, inf, 70000.0f}) {
        auto v = logits(70, 1);
        v.back() = x;
        rejects([&] { make_record(v); });
    }
    auto v = logits(256, 1);
    std::vector<double> g(256);
    for (double t : {0.0, -1.0, static_cast<double>(nan), static_cast<double>(inf)})
        rejects([&] { distill(good, v, g, {t}); });
    v.back() = nan;
    rejects([&] { distill(good, v, g); });
    g.pop_back();
    rejects([&] { distill(good, v, g); });
    rejects([&] { distill_batch({}, 0, {}, {}); });
    rejects([&] { distill_buckets(good, 256, v, g); });
}

void checksums() {
    constexpr std::string_view known = "123456789";
    CHECK(crc32c(std::as_bytes(std::span(known))) == 0xe3069283u);
    File file;
    {
        Writer unfinished(file.path, big_vocab);
        unfinished.append(synthetic(3));
    }
    rejects([&] { Reader reader(file.path); });
    Writer writer(file.path, big_vocab, 1);
    writer.append(synthetic(1));
    writer.append(synthetic(2));
    writer.finish();
    std::vector<std::byte> bytes(fs::file_size(file.path));
    std::ifstream(file.path, std::ios::binary).read(reinterpret_cast<char*>(bytes.data()),
        static_cast<std::streamsize>(bytes.size()));
    const auto save = [&] {
        std::ofstream(file.path, std::ios::binary).write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    };
    auto fix_crc = [&](std::size_t start, std::size_t length) {
        const auto crc = crc32c(std::span(bytes).subspan(start, length));
        for (int i = 0; i < 4; ++i)
            bytes[start + length + i] = static_cast<std::byte>((crc >> (8 * i)) & 255);
    };
    CHECK(bytes[48] == std::byte{1} && bytes[49] == std::byte{0});
    bytes[20] ^= std::byte{1};
    save();
    rejects([&] { Reader reader(file.path); });
    bytes[20] ^= std::byte{1};

    constexpr auto second = header_bytes + record_bytes + 4;
    bytes[second + record_bytes - 4] ^= std::byte{1};
    save();
    {
        Reader reader(file.path);
        CHECK(reader.at(0) == synthetic(1));
        rejects<std::runtime_error>([&] { reader.at(1); });
        CHECK(reader.at(0) == synthetic(1));
    }
    // A correct checksum must never bypass semantic tail validation.
    fix_crc(second, record_bytes);
    save();
    rejects<std::invalid_argument>([&] { Reader(file.path).verify_all(); });
    rejects<std::invalid_argument>([&] { Reader(file.path).at(1); });
    bytes.pop_back();
    save();
    rejects([&] { Reader reader(file.path); });
    std::fill_n(bytes.begin() + 32, 8, std::byte{255});
    fix_crc(0, 44);
    save();
    rejects<std::overflow_error>([&] { Reader reader(file.path); });
}

void random_access() {
    File file;
    constexpr std::uint32_t rows = 100000;
    Writer writer(file.path, big_vocab, 257);
    for (std::uint32_t i = 0; i < rows; ++i) writer.append(synthetic(i));
    writer.finish();
    Reader reader(file.path);
    CHECK(reader.size() == rows);
    CHECK(reader.at(rows - 1) == synthetic(rows - 1));
    CHECK(reader.at(0) == synthetic(0));
    std::mt19937 rng(42);
    for (int i = 0; i < 350; ++i) {
        const std::uint32_t n = 1 + rng() % 600;
        const std::uint32_t first = rng() % (rows - n + 1);
        auto batch = reader.slice(first, n);
        for (std::uint32_t j = 0; j < n; ++j) CHECK(batch[j] == synthetic(first + j));
    }
    CHECK(reader.slice(rows, 0).empty());
    rejects<std::out_of_range>([&] { reader.slice(rows - 1, 2); });
    rejects<std::out_of_range>([&] { reader.at(UINT64_MAX); });
    rejects<std::out_of_range>([&] { reader.slice(1, SIZE_MAX); });
}
} // namespace test

int main(int argc, char** argv) {
    using namespace test;
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    try {
        if (name == "backend_parity" && !kld::avx2_available()) {
            backend_parity(); // Also verify fallback behavior.
            return 77;
        }
        const std::pair<std::string_view, void(*)()> cases[] = {
            {"fp16", fp16}, {"compression", compression}, {"conservation", conservation},
            {"round_trip", round_trip}, {"validation", validation}, {"checksums", checksums},
            {"random_access", random_access}, {"backend_parity", backend_parity},
            {"gradient", gradient}, {"temperature", temperature}, {"extremes", extremes},
            {"reference", reference}
        };
        for (auto [label, run] : cases) {
            if (label == name) {
                run();
                return 0;
            }
        }
        return 2;
    } catch (const std::exception& e) {
        std::cerr << name << " failed: " << e.what() << '\n';
        return 1;
    }
}
