#pragma once

#include <fpverify/metrics.hpp>

#include <cstdint>
#include <iosfwd>
#include <optional>
#include <vector>

namespace fpverify {

enum class Precision : std::uint8_t { FP32 = 1, FP16 = 2, BF16 = 3 };
enum class Kind : std::uint8_t { Activation = 1, Logits = 2 };

struct Record {
    std::uint32_t layer;
    Kind kind;
    std::vector<float> values;
};

// One precision per stream. In ascending (layer, kind) order, write exactly
// count nonempty records and call finish() to validate the count and flush.
class DumpWriter {
public:
    DumpWriter(std::ostream& output, Precision precision, std::uint32_t count);
    void write(std::uint32_t layer, Kind kind, Values values);
    void finish();

private:
    std::ostream& output_;
    Precision precision_;
    std::uint32_t remaining_;
    std::uint64_t last_key_{};
};

class DumpReader {
public:
    explicit DumpReader(std::istream& input);
    Precision precision() const { return precision_; }
    std::uint32_t count() const { return count_; }
    bool read(Record& record);

private:
    std::istream& input_;
    Precision precision_;
    std::uint32_t count_;
    std::uint32_t remaining_;
    std::uint64_t last_key_{};
};

struct LayerReport {
    std::uint32_t layer;
    Kind kind;
    std::size_t width;
    VectorMetrics vector;
    LogitMetrics logits;
};

struct Report {
    Backend backend;
    Precision precision_p;
    Precision precision_q;
    std::optional<std::uint32_t> first_flip_layer;
    std::vector<LayerReport> records;
};

Report verify(std::istream& p, std::istream& q, Backend backend = Backend::Auto);
void write_json(std::ostream& output, const Report& report);

} // namespace fpverify
