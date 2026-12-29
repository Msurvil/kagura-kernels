#include "hsp/hotset_profile.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace hsp {
namespace {
constexpr std::uint16_t kVersion = 1;
constexpr std::uint16_t kQuantBits = 16;
constexpr std::size_t kHeaderWithoutCrc = 48;
constexpr std::size_t kHeaderSize = 52;
constexpr std::uint32_t kCrcPolynomial = 0x82f63b78U;

void append_u16(std::vector<std::uint8_t>& out, std::uint16_t value) {
  out.push_back(static_cast<std::uint8_t>(value));
  out.push_back(static_cast<std::uint8_t>(value >> 8));
}
void append_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (unsigned i = 0; i != 4; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8U * i)));
}
void append_u64(std::vector<std::uint8_t>& out, std::uint64_t value) {
  for (unsigned i = 0; i != 8; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8U * i)));
}
std::uint16_t read_u16(std::span<const std::uint8_t> bytes, std::size_t& pos) {
  if (pos + 2 > bytes.size()) throw std::runtime_error("HSP1 truncated u16");
  const auto value = static_cast<std::uint16_t>(bytes[pos]) |
                     static_cast<std::uint16_t>(bytes[pos + 1] << 8U);
  pos += 2;
  return value;
}
std::uint32_t read_u32(std::span<const std::uint8_t> bytes, std::size_t& pos) {
  if (pos + 4 > bytes.size()) throw std::runtime_error("HSP1 truncated u32");
  std::uint32_t value = 0;
  for (unsigned i = 0; i != 4; ++i) value |= static_cast<std::uint32_t>(bytes[pos + i]) << (8U * i);
  pos += 4;
  return value;
}
std::uint64_t read_u64(std::span<const std::uint8_t> bytes, std::size_t& pos) {
  if (pos + 8 > bytes.size()) throw std::runtime_error("HSP1 truncated u64");
  std::uint64_t value = 0;
  for (unsigned i = 0; i != 8; ++i) value |= static_cast<std::uint64_t>(bytes[pos + i]) << (8U * i);
  pos += 8;
  return value;
}
void patch_u32(std::vector<std::uint8_t>& out, std::size_t pos, std::uint32_t value) {
  for (unsigned i = 0; i != 4; ++i) out[pos + i] = static_cast<std::uint8_t>(value >> (8U * i));
}
std::uint64_t double_bits(double value) { return std::bit_cast<std::uint64_t>(value); }
double bits_double(std::uint64_t bits) { return std::bit_cast<double>(bits); }

std::uint16_t quantize(double value, double scale) {
  if (!(scale > 0.0) || !(value > 0.0)) return 0;
  const double normalized = std::clamp(value / scale, 0.0, 1.0);
  const double q = std::floor(normalized * 65535.0 + 0.5);
  return static_cast<std::uint16_t>(std::clamp(q, 0.0, 65535.0));
}

double cosine_layer(const HotsetProfile& a, const HotsetProfile& b, std::size_t layer) {
  long double dot = 0.0L;
  long double aa = 0.0L;
  long double bb = 0.0L;
  for (std::size_t e = 0; e < a.num_experts(); ++e) {
    const long double af = a.frequency(layer, e);
    const long double bf = b.frequency(layer, e);
    const long double am = a.gate_mass(layer, e);
    const long double bm = b.gate_mass(layer, e);
    dot += af * bf + am * bm;
    aa += af * af + am * am;
    bb += bf * bf + bm * bm;
  }
  if (aa == 0.0L || bb == 0.0L) return (aa == bb) ? 1.0 : 0.0;
  return static_cast<double>(dot / std::sqrt(aa * bb));
}

std::vector<std::uint32_t> top_indices(const HotsetProfile& profile, std::size_t layer,
                                       std::size_t slots) {
  const std::size_t count = std::min(slots, profile.num_experts());
  std::vector<std::uint32_t> ids(profile.num_experts());
  std::iota(ids.begin(), ids.end(), 0U);
  auto score = [&profile, layer](std::uint32_t lhs, std::uint32_t rhs) {
    const double lhs_frequency = profile.frequency(layer, lhs);
    const double rhs_frequency = profile.frequency(layer, rhs);
    if (lhs_frequency != rhs_frequency) return lhs_frequency > rhs_frequency;
    const double lhs_mass = profile.gate_mass(layer, lhs);
    const double rhs_mass = profile.gate_mass(layer, rhs);
    if (lhs_mass != rhs_mass) return lhs_mass > rhs_mass;
    return lhs < rhs;
  };
  std::partial_sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(count), ids.end(), score);
  ids.resize(count);
  return ids;
}

void checked_size(std::size_t layers, std::size_t experts) {
  if (layers == 0 || experts == 0) throw std::invalid_argument("profile dimensions must be nonzero");
  if (layers > std::numeric_limits<std::size_t>::max() / experts)
    throw std::invalid_argument("profile dimensions overflow");
}
std::size_t checked_add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a)
    throw std::runtime_error("HSP1 size overflow");
  return a + b;
}
std::size_t checked_mul(std::size_t a, std::size_t b) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::runtime_error("HSP1 size overflow");
  return a * b;
}

}  // namespace

std::uint32_t crc32c(std::span<const std::uint8_t> bytes) noexcept {
  std::uint32_t crc = 0xffffffffU;
  for (const std::uint8_t byte : bytes) {
    crc ^= byte;
    for (unsigned bit = 0; bit != 8; ++bit)
      crc = (crc >> 1U) ^ ((crc & 1U) ? kCrcPolynomial : 0U);
  }
  return ~crc;
}

HotsetProfile::HotsetProfile(std::size_t num_layers, std::size_t num_experts,
                             double half_life_tokens, std::uint64_t decay_every_n_tokens)
    : num_layers_(num_layers), num_experts_(num_experts), half_life_tokens_(half_life_tokens),
      decay_every_n_tokens_(decay_every_n_tokens), decay_factor_(0.0) {
  checked_size(num_layers, num_experts);
  if (num_layers > std::numeric_limits<std::uint32_t>::max() ||
      num_experts > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument("profile dimensions exceed codec limits");
  if (!(half_life_tokens > 0.0) || !std::isfinite(half_life_tokens))
    throw std::invalid_argument("half life must be finite and positive");
  if (decay_every_n_tokens == 0) throw std::invalid_argument("decay interval must be nonzero");
  frequencies_.assign(num_layers * num_experts, 0.0);
  gate_masses_.assign(num_layers * num_experts, 0.0);
  decay_factor_ = std::exp2(-static_cast<double>(decay_every_n_tokens) / half_life_tokens);
  if (!std::isfinite(decay_factor_) || decay_factor_ < 0.0 || decay_factor_ > 1.0)
    throw std::invalid_argument("invalid decay factor");
}

void HotsetProfile::decay_periods(std::uint64_t periods) {
  if (periods == 0) return;
  const double factor = std::pow(decay_factor_, static_cast<double>(periods));
  for (double& value : frequencies_) value *= factor;
  for (double& value : gate_masses_) value *= factor;
}

void HotsetProfile::advance_tokens(std::uint64_t tokens) {
  if (tokens == 0) return;
  warm_plan_hint_.clear();
  const std::uint64_t old = tokens_since_decay_;
  const std::uint64_t until = decay_every_n_tokens_ - old;
  const std::uint64_t periods = tokens >= until ? 1 + (tokens - until) / decay_every_n_tokens_ : 0;
  if (periods != 0) {
    const std::uint64_t remainder = (tokens - until) % decay_every_n_tokens_;
    tokens_since_decay_ = remainder;
    decay_periods(periods);
  } else {
    tokens_since_decay_ = old + tokens;
  }
  if (std::numeric_limits<std::uint64_t>::max() - total_tokens_ < tokens)
    total_tokens_ = std::numeric_limits<std::uint64_t>::max();
  else
    total_tokens_ += tokens;
}

void HotsetProfile::update(std::size_t layer, std::size_t expert, double gate_weight) {
  if (layer >= num_layers_ || expert >= num_experts_) throw std::out_of_range("profile index");
  if (!std::isfinite(gate_weight) || gate_weight < 0.0)
    throw std::invalid_argument("gate weight must be finite and nonnegative");
  const std::size_t index = offset(layer, expert);
  if (frequencies_[index] < std::numeric_limits<double>::max()) {
    frequencies_[index] = std::min(std::numeric_limits<double>::max(), frequencies_[index] + 1.0);
  }
  if (gate_weight > std::numeric_limits<double>::max() - gate_masses_[index])
    gate_masses_[index] = std::numeric_limits<double>::max();
  else
    gate_masses_[index] += gate_weight;
  warm_plan_hint_.clear();
  advance_tokens(1);
}

void HotsetProfile::merge(const HotsetProfile& other, double domain_weight) {
  if (num_layers_ != other.num_layers_ || num_experts_ != other.num_experts_ ||
      half_life_tokens_ != other.half_life_tokens_ ||
      decay_every_n_tokens_ != other.decay_every_n_tokens_)
    throw std::invalid_argument("profile configuration mismatch");
  if (!std::isfinite(domain_weight) || domain_weight < 0.0)
    throw std::invalid_argument("domain weight must be finite and nonnegative");
  std::vector<double> scaled_frequency(frequencies_.size());
  std::vector<double> scaled_mass(gate_masses_.size());
  for (std::size_t i = 0; i < frequencies_.size(); ++i) {
    scaled_frequency[i] = other.frequencies_[i] * domain_weight;
    scaled_mass[i] = other.gate_masses_[i] * domain_weight;
    if (!std::isfinite(scaled_frequency[i]) || !std::isfinite(scaled_mass[i]) ||
        scaled_frequency[i] > std::numeric_limits<double>::max() - frequencies_[i] ||
        scaled_mass[i] > std::numeric_limits<double>::max() - gate_masses_[i])
      throw std::overflow_error("profile merge overflow");
  }
  warm_plan_hint_.clear();
  for (std::size_t i = 0; i < frequencies_.size(); ++i) {
    frequencies_[i] += scaled_frequency[i];
    gate_masses_[i] += scaled_mass[i];
  }
  if (std::numeric_limits<std::uint64_t>::max() - total_tokens_ < other.total_tokens_)
    total_tokens_ = std::numeric_limits<std::uint64_t>::max();
  else
    total_tokens_ += other.total_tokens_;
}

double HotsetProfile::frequency(std::size_t layer, std::size_t expert) const {
  if (layer >= num_layers_ || expert >= num_experts_) throw std::out_of_range("profile index");
  return frequencies_[offset(layer, expert)];
}

double HotsetProfile::gate_mass(std::size_t layer, std::size_t expert) const {
  if (layer >= num_layers_ || expert >= num_experts_) throw std::out_of_range("profile index");
  return gate_masses_[offset(layer, expert)];
}

std::vector<std::vector<std::uint32_t>> HotsetProfile::compute_warm_plan(
    std::size_t slots_per_layer) const {
  std::vector<std::vector<std::uint32_t>> plan;
  plan.reserve(num_layers_);
  for (std::size_t layer = 0; layer < num_layers_; ++layer)
    plan.push_back(top_indices(*this, layer, slots_per_layer));
  return plan;
}

std::vector<std::uint8_t> encode(const HotsetProfile& profile) {
  const std::size_t layers = profile.num_layers_;
  const std::size_t experts = profile.num_experts_;
  const std::size_t elements = layers * experts;
  const std::size_t top_k = std::min<std::size_t>(experts, 16);
  std::vector<double> frequency_scales(layers, 0.0);
  std::vector<double> mass_scales(layers, 0.0);
  for (std::size_t l = 0; l < layers; ++l) {
    for (std::size_t e = 0; e < experts; ++e) {
      const double frequency = profile.frequencies_[profile.offset(l, e)];
      const double mass = profile.gate_masses_[profile.offset(l, e)];
      if (!std::isfinite(frequency) || frequency < 0.0 || !std::isfinite(mass) || mass < 0.0)
        throw std::runtime_error("profile contains non-finite or negative values");
      frequency_scales[l] = std::max(frequency_scales[l], frequency);
      mass_scales[l] = std::max(mass_scales[l], mass);
    }
  }
  std::vector<std::uint8_t> out;
  out.reserve(kHeaderSize + layers * 16 + elements * 4 + layers * top_k * 4 + 4);
  out.insert(out.end(), {'H', 'S', 'P', '1'});
  append_u16(out, kVersion);
  append_u16(out, 0);
  append_u32(out, static_cast<std::uint32_t>(layers));
  append_u32(out, static_cast<std::uint32_t>(experts));
  append_u64(out, profile.total_tokens_);
  append_u64(out, double_bits(profile.half_life_tokens_));
  append_u64(out, profile.decay_every_n_tokens_);
  append_u32(out, static_cast<std::uint32_t>(top_k));
  append_u16(out, kQuantBits);
  append_u16(out, 0);
  append_u32(out, 0);
  patch_u32(out, kHeaderWithoutCrc, crc32c(std::span<const std::uint8_t>(out.data(), kHeaderWithoutCrc)));
  for (double scale : frequency_scales) append_u64(out, double_bits(scale));
  for (double scale : mass_scales) append_u64(out, double_bits(scale));
  for (std::size_t l = 0; l < layers; ++l)
    for (std::size_t e = 0; e < experts; ++e)
      append_u16(out, quantize(profile.frequencies_[profile.offset(l, e)], frequency_scales[l]));
  for (std::size_t l = 0; l < layers; ++l)
    for (std::size_t e = 0; e < experts; ++e)
      append_u16(out, quantize(profile.gate_masses_[profile.offset(l, e)], mass_scales[l]));
  for (std::size_t l = 0; l < layers; ++l) {
    const bool have_hint = profile.warm_plan_hint_.size() == layers &&
                           profile.warm_plan_hint_[l].size() == top_k;
    const auto plan = have_hint ? profile.warm_plan_hint_[l] : top_indices(profile, l, top_k);
    for (std::size_t k = 0; k < top_k; ++k) append_u32(out, plan[k]);
  }
  append_u32(out, crc32c(std::span<const std::uint8_t>(out.data() + kHeaderSize,
                                                        out.size() - kHeaderSize)));
  return out;
}

HotsetProfile decode(std::span<const std::uint8_t> bytes) {
  if (bytes.size() < kHeaderSize + 4) throw std::runtime_error("HSP1 truncated file");
  if (bytes[0] != 'H' || bytes[1] != 'S' || bytes[2] != 'P' || bytes[3] != '1')
    throw std::runtime_error("HSP1 bad magic");
  std::size_t pos = 4;
  const auto version = read_u16(bytes, pos);
  if (version != kVersion) throw std::runtime_error("HSP1 unsupported version");
  (void)read_u16(bytes, pos);
  const auto layers = read_u32(bytes, pos);
  const auto experts = read_u32(bytes, pos);
  const auto total_tokens = read_u64(bytes, pos);
  const auto half_life_bits = read_u64(bytes, pos);
  const auto decay_every = read_u64(bytes, pos);
  const auto top_k = read_u32(bytes, pos);
  const auto quant_bits = read_u16(bytes, pos);
  (void)read_u16(bytes, pos);
  const auto header_crc = read_u32(bytes, pos);
  if (header_crc != crc32c(bytes.first(kHeaderWithoutCrc))) throw std::runtime_error("HSP1 header CRC mismatch");
  if (quant_bits != kQuantBits || layers == 0 || experts == 0 || top_k > experts)
    throw std::runtime_error("HSP1 invalid metadata");
  checked_size(layers, experts);
  const std::size_t elements = checked_mul(static_cast<std::size_t>(layers),
                                           static_cast<std::size_t>(experts));
  std::size_t required = kHeaderSize;
  required = checked_add(required, checked_mul(static_cast<std::size_t>(layers), 16));
  required = checked_add(required, checked_mul(elements, 4));
  required = checked_add(required, checked_mul(checked_mul(static_cast<std::size_t>(layers),
                                                            static_cast<std::size_t>(top_k)), 4));
  required = checked_add(required, 4);
  if (required != bytes.size()) throw std::runtime_error("HSP1 size mismatch");
  const std::uint32_t expected_payload_crc = crc32c(bytes.subspan(kHeaderSize, bytes.size() - kHeaderSize - 4));
  std::size_t crc_pos = bytes.size() - 4;
  const std::uint32_t actual_payload_crc = static_cast<std::uint32_t>(bytes[crc_pos]) |
      (static_cast<std::uint32_t>(bytes[crc_pos + 1]) << 8U) |
      (static_cast<std::uint32_t>(bytes[crc_pos + 2]) << 16U) |
      (static_cast<std::uint32_t>(bytes[crc_pos + 3]) << 24U);
  if (expected_payload_crc != actual_payload_crc) throw std::runtime_error("HSP1 payload CRC mismatch");

  HotsetProfile profile(layers, experts, bits_double(half_life_bits), decay_every);
  profile.total_tokens_ = total_tokens;
  profile.tokens_since_decay_ = total_tokens % decay_every;
  std::vector<double> frequency_scales(layers), mass_scales(layers);
  for (double& scale : frequency_scales) {
    scale = bits_double(read_u64(bytes, pos));
    if (!std::isfinite(scale) || scale < 0.0) throw std::runtime_error("HSP1 invalid frequency scale");
  }
  for (double& scale : mass_scales) {
    scale = bits_double(read_u64(bytes, pos));
    if (!std::isfinite(scale) || scale < 0.0) throw std::runtime_error("HSP1 invalid mass scale");
  }
  for (std::size_t l = 0; l < layers; ++l)
    for (std::size_t e = 0; e < experts; ++e) {
      const auto q = read_u16(bytes, pos);
      profile.frequencies_[profile.offset(l, e)] = frequency_scales[l] * static_cast<double>(q) / 65535.0;
    }
  for (std::size_t l = 0; l < layers; ++l)
    for (std::size_t e = 0; e < experts; ++e) {
      const auto q = read_u16(bytes, pos);
      profile.gate_masses_[profile.offset(l, e)] = mass_scales[l] * static_cast<double>(q) / 65535.0;
    }
  profile.warm_plan_hint_.resize(layers);
  for (std::size_t l = 0; l < layers; ++l) {
    profile.warm_plan_hint_[l].reserve(top_k);
    for (std::size_t k = 0; k < top_k; ++k) {
      const auto id = read_u32(bytes, pos);
      if (id >= experts) throw std::runtime_error("HSP1 warm plan expert out of range");
      profile.warm_plan_hint_[l].push_back(id);
    }
  }
  if (pos != bytes.size() - 4) throw std::runtime_error("HSP1 parse boundary mismatch");
  return profile;
}

ProfileComparison compare_profiles(const HotsetProfile& a, const HotsetProfile& b,
                                   std::span<const ReplayEvent> replay,
                                   std::size_t slots_per_layer) {
  if (a.num_layers_ != b.num_layers_ || a.num_experts_ != b.num_experts_)
    throw std::invalid_argument("profile dimensions mismatch");
  ProfileComparison result;
  result.jaccard_overlap.resize(a.num_layers_);
  result.cosine_similarity.resize(a.num_layers_);
  result.cold_start_hit_rate_lift.resize(a.num_layers_);
  const auto plan_a = a.compute_warm_plan(slots_per_layer);
  const auto plan_b = b.compute_warm_plan(slots_per_layer);
  for (std::size_t l = 0; l < a.num_layers_; ++l) {
    std::size_t intersection = 0;
    for (const auto id : plan_a[l])
      if (std::find(plan_b[l].begin(), plan_b[l].end(), id) != plan_b[l].end()) ++intersection;
    const std::size_t union_size = plan_a[l].size() + plan_b[l].size() - intersection;
    result.jaccard_overlap[l] = union_size == 0 ? 1.0 : static_cast<double>(intersection) / union_size;
    result.cosine_similarity[l] = cosine_layer(a, b, l);
    std::size_t seen = 0;
    std::size_t hits_a = 0;
    std::size_t hits_b = 0;
    for (const auto& event : replay) {
      if (event.layer != l) continue;
      ++seen;
      if (std::find(plan_a[l].begin(), plan_a[l].end(), event.expert) != plan_a[l].end()) ++hits_a;
      if (std::find(plan_b[l].begin(), plan_b[l].end(), event.expert) != plan_b[l].end()) ++hits_b;
    }
    if (seen == 0) {
      result.cold_start_hit_rate_lift[l] = 0.0;
    } else {
      const double rate_a = static_cast<double>(hits_a) / static_cast<double>(seen);
      const double rate_b = static_cast<double>(hits_b) / static_cast<double>(seen);
      result.cold_start_hit_rate_lift[l] = rate_b - rate_a;
    }
  }
  return result;
}

ProfileComparison compare_profiles(const HotsetProfile& a, const HotsetProfile& b,
                                   std::size_t slots_per_layer) {
  return compare_profiles(a, b, std::span<const ReplayEvent>{}, slots_per_layer);
}

}  // namespace hsp
