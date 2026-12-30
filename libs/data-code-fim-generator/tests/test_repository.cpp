#include "test.hpp"

#include <utility>

int main() {
  fim::FimSampleView row;
  fim::RepositoryGenerator empty({});
  CHECK(!empty.next(row));
  const std::vector<fim::SourceFile> files{
      {"a.py", "x=1"}, {"b.rs", "fn b() {}"}, {"c.ts", "// 🚀"}};
  fim::GeneratorConfig cfg;
  cfg.max_context_files = 3;
  fim::RepositoryGenerator repo(files, cfg);
  CHECK(repo.next(row));
  CHECK(row.path == "a.py" && row.language == fim::Language::Python);
  CHECK(row.context == "c.ts\n// 🚀\nb.rs\nfn b() {}\n");
  CHECK(row.source == "x=1" && row.reconstructs());
  CHECK(row.sample_id == 0);
  const std::string context(row.context);
  const auto first = row;
  CHECK(repo.next(row));
  CHECK(row.path == "b.rs" && row.context == "a.py\nx=1\nc.ts\n// 🚀\n");
  CHECK(row.sample_id == 1 && row.reconstructs());
  CHECK(repo.next(row));
  CHECK(row.path == "c.ts" && row.sample_id == 2);
  CHECK(repo.stats().samples == 3 && repo.stats().source_bytes == 19);
  CHECK(repo.stats().context_bytes == 2 * (19 + 3 * 6));
  repo.reset();
  CHECK(repo.stats().samples == 0 && repo.stats().context_bytes == 0);
  CHECK(repo.next(row));
  CHECK(row.middle == first.middle && row.format == first.format && row.context == context);

  cfg.max_context_bytes = 9;
  fim::RepositoryGenerator capped(files, cfg);
  CHECK(capped.next(row) && row.context.empty());
  CHECK(capped.next(row) && row.context == "a.py\nx=1\n");
  CHECK(capped.next(row) && row.context == "a.py\nx=1\n");
  auto moved = std::move(capped);
  CHECK(moved.next(row) && row.path == "a.py" && row.reconstructs());
  fim::RepositoryGenerator solo({{"a.c", "a;"}}, cfg);
  CHECK(solo.next(row) && row.context.empty());

  cfg.fim_rate = 0.5;
  cfg.max_context_files = 0;
  fim::RepositoryGenerator sampled(files, cfg);
  for (std::size_t i = 0; i < 30000; ++i) {
    if (sampled.next(row)) {
      CHECK(row.path == files[i % 3].path);
      CHECK(row.context.empty() && row.sample_id + 1 == sampled.stats().samples);
    }
  }
  CHECK(sampled.stats().samples > 14500 && sampled.stats().samples < 15500);
}
