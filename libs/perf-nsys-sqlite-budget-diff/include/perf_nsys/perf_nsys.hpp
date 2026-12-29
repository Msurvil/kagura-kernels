#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iosfwd>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace perf_nsys {

enum class Bucket : std::uint8_t {
  ComputeKernel = 0,
  HostToDevice,
  DeviceToHost,
  StorageIo,
  CpuCompute,
  SyncBarrier,
  GraphLaunch,
  IdleGap,
  Count
};

constexpr std::size_t bucket_count = static_cast<std::size_t>(Bucket::Count);
std::string_view bucket_name(Bucket bucket) noexcept;

enum class ForbiddenKind : std::uint8_t {
  None = 0,
  GraphReinstantiation,
  DeviceWideSync,
  FallbackKernel
};
std::string_view forbidden_name(ForbiddenKind kind) noexcept;

struct TraceEvent {
  std::uint32_t round = 0;
  double start_ms = 0.0;
  double duration_ms = 0.0;
  std::string_view name{};
};

struct EventRecord {
  std::uint32_t round = 0;
  double start_ms = 0.0;
  double duration_ms = 0.0;
  std::string name;
};

class TraceCategorizer {
 public:
  Bucket classify(std::string_view event_name) const noexcept;
  ForbiddenKind forbidden(std::string_view event_name) const noexcept;
  bool is_forbidden(std::string_view event_name) const noexcept {
    return forbidden(event_name) != ForbiddenKind::None;
  }

  void add(const TraceEvent& event, std::array<double, bucket_count>& buckets,
           double& total_ms, ForbiddenKind& forbidden_kind) const noexcept;
  bool summarize(std::span<const TraceEvent> events, std::vector<struct RoundSummary>& out,
                 std::string* error = nullptr) const;
};

struct RoundSummary {
  std::uint32_t round = 0;
  std::array<double, bucket_count> buckets{};
  double total_round_ms = 0.0;
  ForbiddenKind forbidden = ForbiddenKind::None;

  double bucket(Bucket which) const noexcept { return buckets[static_cast<std::size_t>(which)]; }
  bool accounting_ok(double epsilon = 1e-9) const noexcept;
};

struct ParseResult {
  bool ok = false;
  std::size_t records = 0;
  std::string error;
};

using EventSink = std::function<bool(const TraceEvent&)>;

class TraceLoader {
 public:
  // The first non-empty line may contain a header. Names accepted for columns are
  // round, start/time, duration/dur, and name/event/label. Delimiter zero auto-detects comma or tab.
  static ParseResult csv(std::istream& input, const EventSink& sink, char delimiter = 0);
  static ParseResult csv_text(std::string_view text, const EventSink& sink, char delimiter = 0);
  static ParseResult csv_file(const std::string& path, const EventSink& sink, char delimiter = 0);
  static bool read_records(std::istream& input, std::vector<EventRecord>& out,
                           char delimiter = 0, std::string* error = nullptr);
};

class SqliteTraceReader {
 public:
  // Reads a table whose event columns use the same names as the CSV loader.
  // table_name may be empty, in which case the first ordinary user table is used.
  static ParseResult file(const std::string& path, const EventSink& sink,
                          std::string_view table_name = {});
  static bool read_records(const std::string& path, std::vector<EventRecord>& out,
                           std::string_view table_name = {}, std::string* error = nullptr);
};

struct BudgetConfig {
  double max_regress_pct = 3.0;
  bool forbidden_fail_closed = true;
  double accounting_epsilon_ms = 1e-7;
};

struct BucketDiff {
  Bucket bucket = Bucket::ComputeKernel;
  double before_ms = 0.0;
  double after_ms = 0.0;
  double delta_pct = 0.0;
  bool pass = true;
};

struct RoundDiff {
  std::uint32_t round = 0;
  double before_total_ms = 0.0;
  double after_total_ms = 0.0;
  double total_delta_pct = 0.0;
  bool pass = true;
  ForbiddenKind before_forbidden = ForbiddenKind::None;
  ForbiddenKind after_forbidden = ForbiddenKind::None;
  std::array<BucketDiff, bucket_count> buckets{};
};

class BudgetDiffGate {
 public:
  explicit BudgetDiffGate(BudgetConfig config = {});
  bool compare(std::span<const RoundSummary> baseline, std::span<const RoundSummary> candidate,
               std::vector<RoundDiff>& output, std::string* error = nullptr) const;
  std::string markdown(std::span<const RoundDiff> diffs) const;
  std::string json(std::span<const RoundDiff> diffs) const;
  const BudgetConfig& config() const noexcept { return config_; }

 private:
  BudgetConfig config_;
};

}  // namespace perf_nsys

