#include "check.hpp"
#include "nvme_telemetry/export.hpp"

#include <locale>
#include <stdexcept>

using namespace nvme_telemetry;

namespace {
constexpr std::string_view csv =
    "stage,p50_ns,p90_ns,p99_ns,p999_ns,mean_ns,accepted,excluded,total_bytes,"
    "span_ns,busy_ns,effective_gbps,overlap_efficiency\n"
    "queue_wait,10,10,10,10,10,1,0,100,40,40,2.5,0\n"
    "ttfb_io,10,10,10,10,10,1,0,100,40,40,2.5,0\n"
    "io_tail,10,10,10,10,10,1,0,100,40,40,2.5,0\n"
    "h2d_stage,10,10,10,10,10,1,0,100,40,40,2.5,0\n"
    "end_to_end,40,40,40,40,40,1,0,100,40,40,2.5,0\n";

constexpr std::string_view json =
    R"({"accepted":1,"excluded":0,"total_bytes":100,"span_ns":40,"busy_ns":40,)"
    R"("effective_gbps":2.5,"overlap_efficiency":0,"stages":{)"
    R"("queue_wait":{"p50_ns":10,"p90_ns":10,"p99_ns":10,"p999_ns":10,"mean_ns":10},)"
    R"("ttfb_io":{"p50_ns":10,"p90_ns":10,"p99_ns":10,"p999_ns":10,"mean_ns":10},)"
    R"("io_tail":{"p50_ns":10,"p90_ns":10,"p99_ns":10,"p999_ns":10,"mean_ns":10},)"
    R"("h2d_stage":{"p50_ns":10,"p90_ns":10,"p99_ns":10,"p999_ns":10,"mean_ns":10},)"
    R"("end_to_end":{"p50_ns":40,"p90_ns":40,"p99_ns":40,"p999_ns":40,"mean_ns":40}}})"
    "\n";

class CommaDecimal : public std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};

void reject(std::span<const std::byte> bytes) {
    test::expect_throw<std::invalid_argument>([&] { (void)load_trace(bytes); });
}
} // namespace

int main() {
    std::vector<IoRequestRecord> input{test::request(0x1122334455667788ULL)};
    input.front().flags |= 0x80000000U;
    auto summary = analyze(input);
    const auto old = std::locale::global(std::locale(std::locale::classic(), new CommaDecimal));
    CHECK(summary_csv(summary) == csv);
    CHECK(summary_json(summary) == json);
    std::locale::global(old);
    summary.stages[0].mean_ns = std::numeric_limits<double>::infinity();
    test::expect_throw<std::invalid_argument>([&] { (void)summary_json(summary); });

    const auto empty = dump_trace({});
    CHECK(empty.size() == 28 && load_trace(empty).empty());
    const auto bytes = dump_trace(input);
    CHECK(bytes.size() == 92 && bytes == dump_trace(input));
    CHECK(bytes[0] == std::byte{'N'} && bytes[8] == std::byte{1} && bytes[16] == std::byte{1});
    CHECK(bytes[24] == std::byte{0x88} && bytes[31] == std::byte{0x11});
    CHECK(bytes[88] == std::byte{4} && bytes[89] == std::byte{0xee});
    CHECK(bytes[90] == std::byte{0xe1} && bytes[91] == std::byte{0x1e});
    CHECK(load_trace(bytes) == input);

    for (std::size_t i = 0; i < bytes.size(); ++i) {
        reject(std::span(bytes).first(i));
        auto damaged = bytes;
        damaged[i] ^= std::byte{0x04};
        reject(damaged);
    }
    auto extra = bytes;
    extra.push_back(std::byte{});
    reject(extra);
    auto hostile_count = bytes;
    for (std::size_t i = 16; i < 24; ++i) hostile_count[i] = std::byte{0xff};
    reject(hostile_count);

    input.emplace_back();
    input.push_back(test::request(test::limit, test::limit, 0));
    input.back().flags = IoRequestRecord::failed;
    const std::filesystem::path path("test-telemetry-roundtrip.bin");
    save_trace(path, input);
    CHECK(load_trace_file(path) == input);
    CHECK(std::filesystem::remove(path));
    test::expect_throw<std::ios_base::failure>([&] { (void)load_trace_file(path); });
}
