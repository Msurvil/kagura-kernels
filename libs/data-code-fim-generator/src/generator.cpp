#include <data_code_fim_generator/fim.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace data_code_fim {
namespace {

void validate(const GeneratorConfig& config) {
  const auto probability = [](double x) { return x >= 0 && x <= 1; };
  if (!probability(config.fim_rate) || !probability(config.syntax_rate) ||
      !probability(config.geometric_probability) || config.geometric_probability == 0) {
    throw std::invalid_argument("Invalid sampling probability");
  }
  if (!std::isfinite(config.psm_ratio) || !std::isfinite(config.spm_ratio) ||
      config.psm_ratio < 0 || config.spm_ratio < 0 ||
      (config.psm_ratio == 0 && config.spm_ratio == 0)) {
    throw std::invalid_argument("Invalid format weights");
  }
  if (config.min_middle_len == 0 || config.max_middle_len < config.min_middle_len ||
      config.middle_len == 0) throw std::invalid_argument("Invalid length configuration");
}

}  // namespace

std::uint64_t SplitMix64::next() noexcept {
  state_ += 0x9e3779b97f4a7c15ULL;
  std::uint64_t z = state_;
  z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31U);
}

std::uint64_t SplitMix64::uniform(std::uint64_t bound) noexcept {
  if (bound == 0) return 0;
  const auto threshold = (std::uint64_t{0} - bound) % bound;
  for (;;) {
    const auto value = next();
    if (value >= threshold) return value % bound;
  }
}

double SplitMix64::unit() noexcept {
  return static_cast<double>(next() >> 11U) * 0x1p-53;
}

bool FimSampleView::reconstructs() const noexcept {
  return middle_begin <= middle_end && middle_end <= source.size() &&
         prefix == source.substr(0, middle_begin) &&
         middle == source.substr(middle_begin, middle_end - middle_begin) &&
         suffix == source.substr(middle_end);
}

SingleFileGenerator::SingleFileGenerator(SourceFileView file, GeneratorConfig config)
    : file_(file), config_(config), rng_(config.seed) {
  validate(config_);
  if (!valid_utf8(file_.path)) throw std::invalid_argument("Invalid UTF-8 path");
  if (file_.language == Language::Unknown) file_.language = language_from_path(file_.path);
  map_ = scan_boundaries(file_.source, file_.language);

  // Scale before normalizing so even two near-maximum finite weights are valid.
  const double scale = std::max(config.psm_ratio, config.spm_ratio);
  const double psm = config.psm_ratio / scale;
  config_.psm_ratio = psm / (psm + config.spm_ratio / scale);
  if (config_.syntax_rate == 0) return;

  groups_.resize(static_cast<std::size_t>(SpanType::MidLine));
  const auto position = [this](std::size_t byte) {
    return std::lower_bound(map_.cuts.begin(), map_.cuts.end(), byte);
  };
  for (std::size_t i = 0; i < map_.spans.size(); ++i) {
    const auto& span = map_.spans[i];
    const auto length = static_cast<std::size_t>(position(span.end) - position(span.begin));
    if (length >= config.min_middle_len && length <= config.max_middle_len) {
      groups_[static_cast<std::size_t>(span.type)].push_back({length, i});
    }
  }
  std::erase_if(groups_, [](const Group& group) { return group.empty(); });
  for (auto& group : groups_) {
    std::sort(group.begin(), group.end(), [](Candidate a, Candidate b) {
      return a.length == b.length ? a.index < b.index : a.length < b.length;
    });
  }
}

std::size_t SingleFileGenerator::choose_middle_length() noexcept {
  const auto lower = config_.min_middle_len;
  const auto upper = config_.max_middle_len;
  const auto available = map_.cuts.size() - 1;
  if (available <= lower) return available;
  if (config_.middle_distribution == MiddleDistribution::Uniform) {
    return lower + static_cast<std::size_t>(rng_.uniform(std::min(upper, available) - lower + 1));
  }
  if (config_.middle_distribution == MiddleDistribution::Geometric) {
    auto length = lower;
    while (length < std::min(upper, available) && rng_.unit() >= config_.geometric_probability) {
      ++length;
    }
    return length;
  }
  return std::clamp(config_.middle_len, lower, std::min(upper, available));
}

Span SingleFileGenerator::choose_span(std::size_t length) noexcept {
  if (rng_.unit() < config_.syntax_rate && !groups_.empty()) {
    const auto& group = groups_[static_cast<std::size_t>(rng_.uniform(groups_.size()))];
    // Pick the closest length in this category, then sample all ties at that length.
    const auto less = [](Candidate item, std::size_t len) { return item.length < len; };
    auto match = std::lower_bound(group.begin(), group.end(), length, less);
    if (match == group.end() ||
        (match != group.begin() && length - (match - 1)->length <= match->length - length)) {
      --match;
    }
    const auto first = std::lower_bound(group.begin(), match + 1, match->length, less);
    const auto last = std::upper_bound(match, group.end(), match->length,
        [](std::size_t len, Candidate item) { return len < item.length; });
    const auto index = static_cast<std::size_t>(rng_.uniform(static_cast<std::size_t>(last - first)));
    return map_.spans[first[index].index];
  }
  const auto start = static_cast<std::size_t>(rng_.uniform(map_.cuts.size() - length));
  return {map_.cuts[start], map_.cuts[start + length], SpanType::MidLine};
}

bool SingleFileGenerator::next(FimSampleView& sample) noexcept {
  if (file_.source.empty() || rng_.unit() >= config_.fim_rate) return false;
  const Span span = choose_span(choose_middle_length());
  const auto format = rng_.unit() < config_.psm_ratio ? FimFormat::PSM : FimFormat::SPM;
  sample = {file_.path, file_.source, {}, file_.source.substr(0, span.begin),
            file_.source.substr(span.begin, span.end - span.begin), file_.source.substr(span.end),
            file_.language, span.type, format, span.begin, span.end, sample_id_++};
  return true;
}

void SingleFileGenerator::reset() noexcept {
  rng_ = SplitMix64(config_.seed);
  sample_id_ = 0;
}

void GenerationStats::observe(const FimSampleView& sample) noexcept {
  ++samples;
  if (sample.format == FimFormat::PSM) ++psm_samples;
  else ++spm_samples;
  source_bytes += sample.source.size();
  context_bytes += sample.context.size();
  auto& stat = by_span[static_cast<std::size_t>(sample.span_type)];
  if (stat.samples == 0 || sample.middle.size() < stat.min_bytes) stat.min_bytes = sample.middle.size();
  stat.max_bytes = std::max(stat.max_bytes, sample.middle.size());
  ++stat.samples;
  stat.middle_bytes += sample.middle.size();
}

RepositoryGenerator::RepositoryGenerator(std::vector<SourceFile> files, GeneratorConfig config)
    : files_(std::move(files)), config_(config) {
  validate(config_);
  samplers_.reserve(files_.size());
  SplitMix64 seeds(config.seed);
  for (const auto& file : files_) {
    config.seed = seeds.next();
    samplers_.emplace_back(SourceFileView{file.path, file.source, file.language}, config);
  }
}

bool RepositoryGenerator::next(FimSampleView& sample) {
  if (samplers_.empty()) return false;
  const auto current = next_file_;
  next_file_ = (current + 1) % files_.size();
  if (!samplers_[current].next(sample)) return false;
  context_.clear();
  auto index = current;
  std::size_t added = 0;
  for (std::size_t step = 1; step < files_.size() && added < config_.max_context_files; ++step) {
    index = index == 0 ? files_.size() - 1 : index - 1;
    const auto& file = files_[index];
    const auto budget = config_.max_context_bytes - context_.size();
    if (budget < 2) break;
    if (file.path.size() > budget - 2 || file.source.size() > budget - 2 - file.path.size()) continue;
    context_.append(file.path).push_back('\n');
    context_.append(file.source).push_back('\n');
    ++added;
  }
  sample.context = context_;
  sample.sample_id = stats_.samples;
  stats_.observe(sample);
  return true;
}

void RepositoryGenerator::reset() noexcept {
  for (auto& sampler : samplers_) sampler.reset();
  context_.clear();
  stats_ = {};
  next_file_ = 0;
}

}  // namespace data_code_fim
