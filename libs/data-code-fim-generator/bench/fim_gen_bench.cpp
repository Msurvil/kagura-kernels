#include <data_code_fim_generator/fim.hpp>

#include <chrono>
#include <cstdio>
#include <iostream>
#include <streambuf>
#include <string>
#include <utility>
#include <vector>

namespace fim = data_code_fim;
namespace {

std::vector<fim::SourceFile> make_files() {
  std::vector<fim::SourceFile> files;
  for (int i = 0; i < 16; ++i) {
    const auto base = "module" + std::to_string(i);
    std::string cpp, python, rust, ts;
    for (int j = 0; j < 8; ++j) {
      const auto name = "total_" + std::to_string(i * 8 + j);
      cpp += "// sum the range\nint " + name + "(int n) {\n"
             "  int value = 0;\n  for (int i = 0; i < n; ++i) { value += i; }\n  return value;\n}\n";
      python += "# sum the range\ndef " + name + "(n):\n    value = 0\n"
                "    for i in range(n):\n        value += i\n    return value\n";
      rust += "// sum the range\nfn " + name + "(n: usize) -> usize {\n    let mut value = 0;\n"
              "    for i in 0..n { value += i; }\n    value\n}\n";
      ts += "// sum the range\nexport function " + name + "(n: number): number {\n"
            "  let value = 0;\n  for (let i = 0; i < n; ++i) { value += i; }\n  return value;\n}\n";
    }
    files.push_back({base + ".cpp", std::move(cpp)});
    files.push_back({base + ".py", std::move(python)});
    files.push_back({base + ".rs", std::move(rust)});
    files.push_back({base + ".ts", std::move(ts)});
  }
  return files;
}

// Measure serialization separately without file system effects.
class CountingSink : public std::streambuf {
 public:
  std::uint64_t bytes = 0;

 protected:
  std::streamsize xsputn(const char*, std::streamsize count) override {
    bytes += static_cast<std::uint64_t>(count);
    return count;
  }
  int_type overflow(int_type c) override {
    if (!traits_type::eq_int_type(c, traits_type::eof())) ++bytes;
    return traits_type::not_eof(c);
  }
};

bool measure(fim::RepositoryGenerator& generator, std::size_t count, bool json) {
  using Clock = std::chrono::steady_clock;
  CountingSink sink;
  std::ostream out(&sink);
  fim::FimSampleView sample;
  generator.reset();
  std::uint64_t checksum = 0;
  const auto start = Clock::now();
  for (std::size_t i = 0; i < count; ++i) {
    if (!generator.next(sample)) return false;
    checksum += sample.middle_begin + sample.middle_end + static_cast<unsigned char>(sample.middle.front());
    if (json) fim::write_jsonl(out, sample);
  }
  const auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
  if (!out || elapsed <= 0 || generator.stats().samples != count) return false;
  const auto bytes = json ? sink.bytes : generator.stats().source_bytes;
  const double rate = static_cast<double>(count) / elapsed;
  std::printf("%s samples=%zu seconds=%.6f samples/sec=%.2f MB/s=%.2f ns/sample=%.2f checksum=%llu\n",
              json ? "jsonl" : "generate", count, elapsed, rate,
              static_cast<double>(bytes) / elapsed / 1e6, 1e9 / rate,
              static_cast<unsigned long long>(checksum));
  generator.stats().write_json(std::cout);
  std::cout << '\n';
  return true;
}

}  // namespace

int main() {
  fim::GeneratorConfig config;
  config.seed = 1234567;
  config.middle_distribution = fim::MiddleDistribution::Uniform;
  config.min_middle_len = 8;
  config.max_middle_len = 128;
  config.max_context_files = 2;
  fim::RepositoryGenerator generator(make_files(), config);
  fim::FimSampleView warmup;
  for (int i = 0; i < 4096; ++i) {
    if (!generator.next(warmup) || !warmup.reconstructs()) return 1;
  }
  return measure(generator, 1'000'000, false) && measure(generator, 100'000, true) ? 0 : 1;
}
