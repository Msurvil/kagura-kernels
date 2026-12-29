#include "check.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <sstream>

namespace test {
namespace {

std::string single(Precision precision, Values x, std::uint32_t layer = 1, Kind kind = Kind::Logits) {
    std::ostringstream stream;
    DumpWriter writer(stream, precision, 1);
    writer.write(layer, kind, x);
    writer.finish();
    return stream.str();
}

Record unpack(const std::string& data) {
    std::istringstream stream(data);
    DumpReader reader(stream);
    Record r;
    CHECK(reader.read(r));
    CHECK(!reader.read(r));
    return r;
}

std::string synthetic(Precision precision, bool candidate) {
    std::ostringstream stream;
    DumpWriter writer(stream, precision, 41);
    for (std::uint32_t layer = 0; layer < 40; ++layer) {
        float row[]{1, 0, 2, 2, 0, 0, 0, 0, 0, -1, 0};
        if (candidate && (layer == 17 || layer == 28)) row[3] = 2.25f;
        writer.write(layer, Kind::Activation, row);
    }
    std::vector<float> vocabulary(131072, -1);
    vocabulary[candidate ? 777 : 888] = 3;
    writer.write(39, Kind::Logits, vocabulary);
    writer.finish();
    return stream.str();
}

void all_encodings(Precision precision) {
    // Supply each possible 16-bit word directly in little-endian order.
    std::string bytes = single(precision, std::vector<float>(65536));
    for (unsigned i = 0; i < 65536; ++i) {
        bytes[24 + 2 * i] = static_cast<char>(i & 255);
        bytes[25 + 2 * i] = static_cast<char>(i >> 8);
    }
    const auto decoded = unpack(bytes);
    const std::string encoded = single(precision, decoded.values);
    for (unsigned i = 0; i < 65536; ++i) {
        const unsigned mag = i & 0x7fffu;
        const unsigned inf = precision == Precision::FP16 ? 0x7c00u : 0x7f80u;
        const float x = decoded.values[i];
        CHECK(static_cast<bool>(std::signbit(x)) == (i >= 32768));
        if (mag > inf) {
            CHECK(std::isnan(x));
            continue; // Payloads of NaNs are canonicalized on write.
        }
        CHECK(std::isinf(x) == (mag == inf));
        CHECK(encoded[24 + 2 * i] == bytes[24 + 2 * i]);
        CHECK(encoded[25 + 2 * i] == bytes[25 + 2 * i]);
    }
}

} // namespace

void ties_flip() {
    for (auto backend : {Backend::Scalar, Backend::Auto}) {
        std::istringstream p(synthetic(Precision::FP32, false));
        std::istringstream q(synthetic(Precision::BF16, true));
        const Report r = verify(p, q, backend);
        CHECK(r.records.size() == 41 && r.first_flip_layer == 17);
        for (std::size_t i = 0; i < 40; ++i) {
            const auto& layer = r.records[i];
            const bool flip = i == 17 || i == 28;
            CHECK(layer.kind == Kind::Activation && layer.layer == i);
            CHECK(layer.logits.p.indices[0] == 2);
            CHECK(layer.logits.q.indices[0] == (flip ? 3u : 2u));
            CHECK(layer.logits.top1_match() == !flip);
            near(layer.logits.p.margin, 0);
            near(layer.logits.q.margin, flip ? 0.25 : 0);
            near(layer.logits.top5_overlap(), 1);
            near(layer.vector.max_abs, flip ? 0.25 : 0);
        }
        const auto& final = r.records.back();
        CHECK(final.kind == Kind::Logits && final.width == 131072);
        CHECK(final.logits.p.indices[0] == 888 && final.logits.q.indices[0] == 777);
        near(final.logits.top5_overlap(), 0.8);
    }
}

void dump_roundtrip(Precision precision) {
    std::stringstream stream;
    DumpWriter writer(stream, precision, 2);
    const float small[]{1, -2, -0.0f, 0, 0.125f, 0x1p-24f, 0x1p-14f};
    std::vector<float> big(5123);
    for (std::size_t i = 0; i < big.size(); ++i) big[i] = static_cast<float>(i % 128);
    writer.write(0, Kind::Activation, small);
    writer.write(15, Kind::Logits, big);
    writer.finish();
    const auto data = stream.str();
    const auto bytes = precision == Precision::FP32 ? 4u : 2u;
    CHECK(data.size() == 36 + (big.size() + std::size(small)) * bytes);
    CHECK(data.substr(0, 4) == "FPVD" && data[4] == 1 && data[8] == 2);
    if (precision == Precision::FP32) CHECK(data.substr(24, 4) == std::string("\0\0\x80\x3f", 4));
    if (precision == Precision::FP16) CHECK(data.substr(24, 2) == std::string("\0\x3c", 2));
    if (precision == Precision::BF16) CHECK(data.substr(24, 2) == std::string("\x80\x3f", 2));
    DumpReader reader(stream);
    CHECK(reader.precision() == precision && reader.count() == 2);
    Record record;
    CHECK(reader.read(record) && record.layer == 0 && record.kind == Kind::Activation);
    CHECK(std::equal(record.values.begin(), record.values.end(), std::begin(small), std::end(small)));
    CHECK(std::signbit(record.values[2]));
    CHECK(reader.read(record) && record.layer == 15 && record.kind == Kind::Logits);
    CHECK(record.values == big && !reader.read(record));

    const float half = precision == Precision::BF16 ? 0x1p-8f : 0x1p-11f;
    const float tricky[]{1 + half, 1 + 3 * half, 0x1p-25f, 0x1.8p-24f, 65504, 65520,
                         std::numeric_limits<float>::denorm_min()};
    const auto values = unpack(single(precision, tricky)).values;
    if (precision == Precision::FP32) {
        CHECK(std::equal(values.begin(), values.end(), std::begin(tricky), std::end(tricky)));
    } else {
        CHECK(values[0] == 1 && values[1] == 1 + 4 * half);
        if (precision == Precision::FP16) {
            CHECK(values[2] == 0 && values[3] == 0x1p-23f);
            CHECK(values[4] == 65504 && std::isinf(values[5]));
        }
        all_encodings(precision);
    }
}

void dump_errors() {
    const float x[]{1, 2};
    const auto data = single(Precision::FP32, x);
    for (std::size_t i = 0; i < data.size(); ++i) rejects([&] { unpack(data.substr(0, i)); });
    rejects([&] { unpack(data + "!"); });
    for (auto offset : {0u, 4u, 5u, 6u, 16u, 17u}) {
        std::string wrong = data;
        wrong[offset] = 9;
        rejects([&] { unpack(wrong); });
    }
    for (auto offset : {8u, 20u}) {
        std::string wrong = data;
        wrong[offset] = 0;
        rejects([&] { unpack(wrong); });
    }
    rejects([&] { unpack(data.substr(0, 20) + std::string(4, '\xff')); });
    rejects([&] { single(Precision::FP16, {}); });
    std::ostringstream out;
    DumpWriter writer(out, Precision::BF16, 2);
    writer.write(1, Kind::Logits, x);
    rejects([&] { writer.finish(); });
    rejects([&] { writer.write(1, Kind::Logits, x); });
    writer.write(2, Kind::Activation, x);
    rejects([&] { writer.write(3, Kind::Activation, x); });
    const float nan[]{1, std::numeric_limits<float>::quiet_NaN()};
    for (const auto& bad : {single(Precision::FP16, x, 2), single(Precision::FP32, x, 1, Kind::Activation),
                            single(Precision::BF16, Values(x).first(1)), out.str(),
                            single(Precision::BF16, nan)}) {
        std::istringstream a(data), b(bad);
        rejects([&] { verify(a, b); });
    }
}

void json() {
    const float zeros[]{0, 0};
    std::istringstream p(single(Precision::FP32, zeros)), q(single(Precision::FP16, zeros));
    auto report = verify(p, q, Backend::Scalar);
    CHECK(!report.first_flip_layer);
    std::ostringstream stream;
    write_json(stream, report);
    CHECK(stream.str() ==
        R"({"backend":"scalar","precision_p":"FP32","precision_q":"FP16","first_flip_layer":null,)"
        R"("records":[{"layer":1,"kind":"logits","width":2,"cosine":1,"rmse":0,"max_abs":0,)"
        R"("kl_pq":0,"js":0,"top1_overlap":1,"top5_overlap":1,)"
        R"("p":{"argmax":0,"margin":0,"tied":true,"top5":[0,1]},)"
        R"("q":{"argmax":0,"margin":0,"tied":true,"top5":[0,1]}}]})" "\n");
    report.records[0].vector.rmse = std::numeric_limits<double>::infinity();
    rejects([&] { write_json(stream, report); });
}

void fixture() {
    std::ofstream p("test-p.fpvd", std::ios::binary), q("test-q.fpvd", std::ios::binary);
    p << synthetic(Precision::FP32, false);
    q << synthetic(Precision::FP16, true);
    CHECK(p.flush() && q.flush());
}

} // namespace test
