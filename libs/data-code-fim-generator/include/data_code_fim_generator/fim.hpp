#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <string>
#include <string_view>
#include <vector>

namespace data_code_fim {

enum class Language { Cpp, Python, Rust, TypeScript, Unknown };
enum class SpanType { Line, Block, FunctionHeader, FunctionBody, Comment, Statement, MidLine };
enum class FimFormat { PSM, SPM };
enum class MiddleDistribution { Fixed, Uniform, Geometric };

[[nodiscard]] Language language_from_path(std::string_view path) noexcept;
[[nodiscard]] std::string_view language_name(Language language) noexcept;
[[nodiscard]] std::string_view span_type_name(SpanType type) noexcept;
[[nodiscard]] std::string_view format_name(FimFormat format) noexcept;
[[nodiscard]] bool valid_utf8(std::string_view text) noexcept;
// Constant-time check for already validated text.
[[nodiscard]] bool is_utf8_boundary(std::string_view text, std::size_t offset) noexcept;

struct Span {
  std::size_t begin;
  std::size_t end;
  SpanType type;
};

struct BoundaryMap {
  std::string_view source;
  std::vector<Span> spans;
  // Byte offsets of each character plus EOF. CRLF counts as one character.
  std::vector<std::size_t> cuts;
};

[[nodiscard]] BoundaryMap scan_boundaries(std::string_view source, Language language);
// Borrows a scan result. The map and the source must outlive the cursor.
class ChunkCursor {
 public:
  ChunkCursor(const BoundaryMap& map, std::size_t max_bytes);
  ChunkCursor(BoundaryMap&&, std::size_t) = delete;
  [[nodiscard]] bool next(std::string_view& chunk) noexcept;
  void reset() noexcept { begin_ = 0; }

 private:
  const BoundaryMap& map_;
  std::size_t max_bytes_;
  std::size_t begin_ = 0;
  std::vector<std::size_t> lines_;
  std::vector<std::size_t> blocks_;
  std::vector<std::size_t> syntax_;
};

// Non-overlapping views in source order. The budget must fit any one character.
[[nodiscard]] std::vector<std::string_view> chunk_source(const BoundaryMap& map,
                                                         std::size_t max_bytes);

class SplitMix64 {
 public:
  explicit SplitMix64(std::uint64_t seed = 0) noexcept : state_(seed) {}
  [[nodiscard]] std::uint64_t next() noexcept;
  [[nodiscard]] std::uint64_t uniform(std::uint64_t bound) noexcept;
  [[nodiscard]] double unit() noexcept;

 private:
  std::uint64_t state_;
};

struct GeneratorConfig {
  double fim_rate = 1.0;
  double psm_ratio = 0.5;
  double spm_ratio = 0.5;
  double syntax_rate = 0.8;
  std::size_t middle_len = 64;
  std::size_t min_middle_len = 1;
  std::size_t max_middle_len = 256;
  MiddleDistribution middle_distribution = MiddleDistribution::Fixed;
  double geometric_probability = 0.1;
  std::size_t max_context_files = 0;
  std::size_t max_context_bytes = 64 * 1024;
  std::uint64_t seed = 0x9e3779b97f4a7c15ULL;
};

struct SourceFileView {
  std::string_view path;
  std::string_view source;
  Language language = Language::Unknown;
};

struct FimSampleView {
  std::string_view path;
  std::string_view source;
  std::string_view context;
  std::string_view prefix;
  std::string_view middle;
  std::string_view suffix;
  Language language = Language::Unknown;
  SpanType span_type = SpanType::MidLine;
  FimFormat format = FimFormat::PSM;
  std::size_t middle_begin = 0;
  std::size_t middle_end = 0;
  std::uint64_t sample_id = 0;

  [[nodiscard]] bool reconstructs() const noexcept;
};

// Borrows immutable file bytes and path. All indexing happens at construction.
class SingleFileGenerator {
 public:
  SingleFileGenerator(SourceFileView file, GeneratorConfig config = {});
  [[nodiscard]] const BoundaryMap& boundary_map() const noexcept { return map_; }
  // One trial. On a miss the output is unchanged.
  [[nodiscard]] bool next(FimSampleView& sample) noexcept;
  void reset() noexcept;

 private:
  struct Candidate {
    std::size_t length;
    std::size_t index;
  };
  using Group = std::vector<Candidate>;

  [[nodiscard]] std::size_t choose_middle_length() noexcept;
  [[nodiscard]] Span choose_span(std::size_t length) noexcept;

  SourceFileView file_;
  GeneratorConfig config_;
  BoundaryMap map_;
  std::vector<Group> groups_;
  SplitMix64 rng_;
  std::uint64_t sample_id_ = 0;
};

struct SpanStats {
  std::uint64_t samples = 0;
  std::uint64_t middle_bytes = 0;
  std::size_t min_bytes = 0;
  std::size_t max_bytes = 0;
};

struct GenerationStats {
  std::uint64_t samples = 0;
  std::uint64_t psm_samples = 0;
  std::uint64_t spm_samples = 0;
  std::uint64_t source_bytes = 0;
  std::uint64_t context_bytes = 0;
  std::array<SpanStats, static_cast<std::size_t>(SpanType::MidLine) + 1> by_span{};

  void observe(const FimSampleView& sample) noexcept;
  void write_json(std::ostream& out) const;
};

struct SourceFile {
  std::string path;
  std::string source;
  Language language = Language::Unknown;
};

class RepositoryGenerator {
 public:
  RepositoryGenerator(std::vector<SourceFile> files, GeneratorConfig config = {});
  RepositoryGenerator(const RepositoryGenerator&) = delete;
  RepositoryGenerator& operator=(const RepositoryGenerator&) = delete;
  RepositoryGenerator(RepositoryGenerator&&) noexcept = default;
  RepositoryGenerator& operator=(RepositoryGenerator&&) noexcept = default;

  // One round-robin trial. Context is valid until the next success or reset.
  [[nodiscard]] bool next(FimSampleView& sample);
  [[nodiscard]] const GenerationStats& stats() const noexcept { return stats_; }
  void reset() noexcept;

 private:
  std::vector<SourceFile> files_;
  std::vector<SingleFileGenerator> samplers_;
  GeneratorConfig config_;
  std::string context_;
  GenerationStats stats_;
  std::size_t next_file_ = 0;
};

void write_jsonl(std::ostream& out, const FimSampleView& sample);
void write_raw(std::ostream& out, const FimSampleView& sample);

}  // namespace data_code_fim
