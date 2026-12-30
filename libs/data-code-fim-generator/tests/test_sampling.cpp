#include "test.hpp"

#include <limits>

int main() {
  fim::SplitMix64 rng(0);
  CHECK(rng.next() == 0xe220a8397b1dcdafULL);
  CHECK(rng.next() == 0x6e789e6aa1b965f4ULL);
  CHECK(rng.next() == 0x06c45d188009454fULL);
  CHECK(rng.uniform(0) == 0 && rng.uniform(1) == 0);

  constexpr fim::SourceFileView file{"x.c", "0123456789"};
  fim::GeneratorConfig cfg;
  cfg.seed = 17;
  cfg.psm_ratio = 3;
  cfg.spm_ratio = 1;
  cfg.syntax_rate = 0;
  cfg.middle_distribution = fim::MiddleDistribution::Uniform;
  cfg.min_middle_len = 2;
  cfg.max_middle_len = 5;
  fim::SingleFileGenerator generator(file, cfg);
  fim::FimSampleView row;
  struct Expected { std::size_t begin, length; bool psm; };
  constexpr Expected expected[] = {
      {3,3,true}, {3,2,true}, {1,4,false}, {0,5,true}, {5,2,true},
      {1,5,false}, {0,2,false}, {6,2,false}, {2,5,true}, {6,4,false}};
  for (int pass = 0; pass < 2; ++pass) {
    std::uint64_t id = 0;
    for (const auto e : expected) {
      CHECK(generator.next(row));
      CHECK(row.middle_begin == e.begin && row.middle.size() == e.length);
      CHECK((row.format == fim::FimFormat::PSM) == e.psm);
      CHECK(row.sample_id == id++);
    }
    generator.reset();
  }

  cfg.fim_rate = 0.4;
  fim::SingleFileGenerator random(file, cfg);
  fim::GenerationStats stats;
  std::array<int, 6> lengths{};
  for (int i = 0; i < 100000; ++i) {
    if (!random.next(row)) continue;
    CHECK(row.middle.size() >= 2 && row.middle.size() <= 5);
    ++lengths[row.middle.size()];
    stats.observe(row);
  }
  CHECK(stats.samples > 39000 && stats.samples < 41000);
  CHECK(stats.psm_samples > 29000 && stats.psm_samples < 31000);
  for (int k = 2; k <= 5; ++k) CHECK(lengths[k] > 9500 && lengths[k] < 10500);

  cfg.fim_rate = 1;
  cfg.psm_ratio = 0;
  cfg.middle_distribution = fim::MiddleDistribution::Geometric;
  cfg.geometric_probability = 0.5;
  fim::SingleFileGenerator geometric(file, cfg);
  lengths = {};
  for (int i = 0; i < 20000; ++i) {
    CHECK(geometric.next(row));
    CHECK(row.format == fim::FimFormat::SPM);
    CHECK(row.middle.size() >= 2 && row.middle.size() <= 5);
    ++lengths[row.middle.size()];
  }
  CHECK(lengths[2] > 9600 && lengths[2] < 10400);
  CHECK(lengths[3] > 4600 && lengths[3] < 5400);
  CHECK(lengths[4] > 2200 && lengths[4] < 2800);
  CHECK(lengths[5] > 2200 && lengths[5] < 2800);

  cfg.middle_distribution = fim::MiddleDistribution::Fixed;
  cfg.middle_len = 4;
  cfg.psm_ratio = 1;
  cfg.spm_ratio = 0;
  fim::SingleFileGenerator fixed(file, cfg);
  for (int i = 0; i < 100; ++i) {
    CHECK(fixed.next(row) && row.middle.size() == 4 && row.format == fim::FimFormat::PSM);
  }
  cfg.fim_rate = 0;
  fim::SingleFileGenerator off(file, cfg);
  CHECK(!off.next(row) && row.sample_id == 99);
  auto rejects = [&] { return test::invalid([&] { fim::SingleFileGenerator invalid(file, cfg); }); };
  cfg.fim_rate = std::numeric_limits<double>::quiet_NaN();
  CHECK(rejects());
  cfg.fim_rate = 1;
  cfg.max_middle_len = 1;
  CHECK(rejects());
  cfg.max_middle_len = 5;
  cfg.psm_ratio = 0;
  CHECK(rejects());
  cfg.psm_ratio = -1;
  CHECK(rejects());
  cfg.psm_ratio = 1;
  cfg.geometric_probability = 0;
  CHECK(rejects());
}
