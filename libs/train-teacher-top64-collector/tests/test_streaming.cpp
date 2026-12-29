#include "support.hpp"

#include <fstream>

namespace {

void check_stream(std::size_t count) {
    std::vector<tk64::Top64> samples;
    for (std::size_t i = 0; i < count; ++i)
        samples.push_back(test::sample(static_cast<std::uint32_t>(i + 1)));
    const auto file = test::encode(samples);
    tk64::Top64Reader reader(test::bytes(file));
    CHECK(reader.size() == count);
    tk64::Top64 value;
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t i = 0; i < count; ++i) {
            CHECK(reader.next(value));
            test::compare(samples[i], value);
            test::compare(samples[count - 1 - i], reader.read(count - 1 - i));
        }
        CHECK(!reader.next(value));
        reader.rewind();
    }
}

} // namespace

int main() {
    using namespace tk64;
    for (std::size_t count : {0, 1, 2, 63, 64, 65, 127, 128, 129, 511}) check_stream(count);
    const auto sample = test::sample();
    std::ostringstream out;
    Top64Writer writer(out);
    auto reject = [&](auto modify) {
        auto copy = sample;
        modify(copy);
        test::throws<std::invalid_argument>([&] { writer.append(copy); });
        CHECK(writer.size() == 0);
    };
    reject([](auto& s) { s.ids[1] = s.ids[0]; });
    reject([](auto& s) { s.ids[63] = s.vocab_size; });
    reject([](auto& s) { s.vocab_size = 63; });
    reject([](auto& s) { s.logits[5] = s.logits[0] + 100; });
    reject([](auto& s) { s.logits[0] = std::numeric_limits<float>::infinity(); });
    reject([](auto& s) { s.logits[23] = std::numeric_limits<float>::quiet_NaN(); });
    reject([](auto& s) { s.logsumexp = std::numeric_limits<double>::quiet_NaN(); });
    reject([](auto& s) { s.p_tail = 1; });
    reject([](auto& s) { s.p_tail = -0.1; });
    writer.append(sample);
    CHECK(writer.size() == 1);
    writer.finish();
    writer.finish();
    test::throws<ArchiveError>([&] { writer.append(sample); });
    CHECK(out.str() == test::encode({&sample, 1}));

    std::ostringstream broken;
    Top64Writer w(broken);
    w.append(sample);
    broken.setstate(std::ios::badbit);
    test::throws<ArchiveError>([&] { w.finish(); });
    test::throws<ArchiveError>([&] { w.append(sample); });
    test::throws<ArchiveError>([&] { w.finish(); });

    std::ostringstream chunks;
    Top64Writer incremental(chunks);
    for (int i = 0; i < 63; ++i) incremental.append(sample);
    CHECK(chunks.str().size() == 16);
    incremental.append(sample);
    CHECK(chunks.str().size() > 16);
    for (int i = 0; i < 63; ++i) incremental.append(sample);
    chunks.setstate(std::ios::badbit);
    test::throws<ArchiveError>([&] { incremental.append(sample); });
    chunks.clear();
    test::throws<ArchiveError>([&] { incremental.finish(); });

    const auto path = std::filesystem::path("tk64-mapped-test.bin");
    {
        Top64Writer disk(path);
        for (int i = 0; i < 65; ++i) disk.append(sample);
        disk.finish();
        Top64Reader mapped(path);
        CHECK(mapped.size() == 65);
        test::compare(sample, mapped.read(64));
    }
    {
        Top64Writer disk(path);
        disk.append(sample);
    }
    test::compare(sample, Top64Reader(path).read(0));
    std::ofstream(path, std::ios::trunc).close();
    test::throws<ArchiveError>([&] { Top64Reader empty(path); });
    CHECK(std::filesystem::remove(path));
    test::throws<ArchiveError>([&] { Top64Reader missing(path); });
}
