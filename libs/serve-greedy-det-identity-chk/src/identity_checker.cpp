#include "ledger/identity_checker.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace ledger::identity {
namespace {

class Sha256 {
 public:
  Sha256() : state_{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                    0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U} {}

  void update(std::string_view input) {
    for (unsigned char byte : input) {
      block_[block_size_++] = byte;
      if (block_size_ == block_.size()) {
        transform();
        bit_count_ += 512;
        block_size_ = 0;
      }
    }
  }

  std::string finish() {
    const std::uint64_t total_bits = bit_count_ + block_size_ * 8U;
    block_[block_size_++] = 0x80U;
    if (block_size_ > 56U) {
      while (block_size_ < 64U) block_[block_size_++] = 0;
      transform();
      block_size_ = 0;
    }
    while (block_size_ < 56U) block_[block_size_++] = 0;
    for (int shift = 56; shift >= 0; shift -= 8) {
      block_[block_size_++] = static_cast<unsigned char>((total_bits >> shift) & 0xffU);
    }
    transform();

    std::ostringstream output;
    output << std::hex << std::setfill('0');
    for (std::uint32_t word : state_) output << std::setw(8) << word;
    return output.str();
  }

 private:
  static constexpr std::array<std::uint32_t, 64> kRoundConstants{
      0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
      0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
      0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
      0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
      0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
      0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
      0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
      0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
      0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
      0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
      0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

  static std::uint32_t rotate_right(std::uint32_t value, unsigned count) {
    return (value >> count) | (value << (32U - count));
  }

  void transform() {
    std::array<std::uint32_t, 64> schedule{};
    for (std::size_t i = 0; i < 16; ++i) {
      schedule[i] = (static_cast<std::uint32_t>(block_[4 * i]) << 24U) |
                    (static_cast<std::uint32_t>(block_[4 * i + 1]) << 16U) |
                    (static_cast<std::uint32_t>(block_[4 * i + 2]) << 8U) |
                    static_cast<std::uint32_t>(block_[4 * i + 3]);
    }
    for (std::size_t i = 16; i < 64; ++i) {
      const std::uint32_t a = schedule[i - 15];
      const std::uint32_t b = schedule[i - 2];
      const std::uint32_t s0 = rotate_right(a, 7) ^ rotate_right(a, 18) ^ (a >> 3U);
      const std::uint32_t s1 = rotate_right(b, 17) ^ rotate_right(b, 19) ^ (b >> 10U);
      schedule[i] = schedule[i - 16] + s0 + schedule[i - 7] + s1;
    }

    std::uint32_t a = state_[0];
    std::uint32_t b = state_[1];
    std::uint32_t c = state_[2];
    std::uint32_t d = state_[3];
    std::uint32_t e = state_[4];
    std::uint32_t f = state_[5];
    std::uint32_t g = state_[6];
    std::uint32_t h = state_[7];
    for (std::size_t i = 0; i < 64; ++i) {
      const std::uint32_t s1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
      const std::uint32_t choose = (e & f) ^ ((~e) & g);
      const std::uint32_t temp1 = h + s1 + choose + kRoundConstants[i] + schedule[i];
      const std::uint32_t s0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
      const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t temp2 = s0 + majority;
      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }
    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<std::uint32_t, 8> state_{};
  std::array<unsigned char, 64> block_{};
  std::size_t block_size_ = 0;
  std::uint64_t bit_count_ = 0;
};

std::string sha256(std::string_view input) {
  Sha256 digest;
  digest.update(input);
  return digest.finish();
}

constexpr std::size_t no_divergence = static_cast<std::size_t>(-1);

GateResult compare_generation(std::string name, const Generation& expected,
                              const Generation& actual) {
  GateResult result;
  result.name = std::move(name);
  result.digest = sha256(actual.sse_transcript);
  result.passed = expected.tokens.size() == actual.tokens.size();
  const std::size_t common = std::min(expected.tokens.size(), actual.tokens.size());
  for (std::size_t i = 0; i < common; ++i) {
    if (expected.tokens[i].id != actual.tokens[i].id ||
        expected.tokens[i].text != actual.tokens[i].text) {
      result.passed = false;
      result.first_divergence = i;
      result.expected_token = expected.tokens[i].id;
      result.actual_token = actual.tokens[i].id;
      result.expected_text = expected.tokens[i].text;
      result.actual_text = actual.tokens[i].text;
      result.detail = "token or text differs";
      return result;
    }
  }
  if (!result.passed) {
    result.first_divergence = common;
    if (common < expected.tokens.size()) {
      result.expected_token = expected.tokens[common].id;
      result.expected_text = expected.tokens[common].text;
    }
    if (common < actual.tokens.size()) {
      result.actual_token = actual.tokens[common].id;
      result.actual_text = actual.tokens[common].text;
    }
    result.detail = "token stream lengths differ";
  }
  return result;
}

std::string escape_json(std::string_view value) {
  std::string escaped;
  escaped.reserve(value.size() + 8U);
  for (char character : value) {
    if (character == '\\' || character == '"') {
      escaped.push_back('\\');
      escaped.push_back(character);
    } else if (character == '\n') {
      escaped += "\\n";
    } else if (character == '\r') {
      escaped += "\\r";
    } else {
      escaped.push_back(character);
    }
  }
  return escaped;
}

bool extract_digest(std::string_view json, std::string_view name, std::string& digest) {
  const std::string needle = "\"name\":\"" + std::string(name) + "\"";
  const std::size_t start = json.find(needle);
  if (start == std::string_view::npos) return false;
  const std::size_t marker = json.find("\"digest\":\"", start + needle.size());
  if (marker == std::string_view::npos) return false;
  const std::size_t value_start = marker + 10U;
  const std::size_t value_end = json.find('"', value_start);
  if (value_end == std::string_view::npos) return false;
  digest.assign(json.substr(value_start, value_end - value_start));
  return true;
}

bool extract_gate_passed(std::string_view json, std::string_view name, bool& passed) {
  const std::string needle = "\"name\":\"" + std::string(name) + "\"";
  const std::size_t start = json.find(needle);
  if (start == std::string_view::npos) return false;
  const std::size_t marker = json.find("\"passed\":", start + needle.size());
  if (marker == std::string_view::npos) return false;
  const std::size_t value_start = marker + 9U;
  if (json.substr(value_start, 4) == "true") {
    passed = true;
    return true;
  }
  if (json.substr(value_start, 5) == "false") {
    passed = false;
    return true;
  }
  return false;
}

bool extract_root_passed(std::string_view json, bool& passed) {
  const std::size_t marker = json.find("{\"passed\":");
  if (marker == std::string_view::npos) return false;
  const std::size_t value_start = marker + 10U;
  if (json.substr(value_start, 4) == "true") {
    passed = true;
    return true;
  }
  if (json.substr(value_start, 5) == "false") {
    passed = false;
    return true;
  }
  return false;
}

}  // namespace

std::string IdentityReport::to_json() const {
  std::string output;
  output.reserve(gates.size() * 240U + 32U);
  output += "{\"passed\":";
  output += passed ? "true" : "false";
  output += ",\"gates\":[";
  for (std::size_t i = 0; i < gates.size(); ++i) {
    if (i != 0) output.push_back(',');
    const GateResult& gate = gates[i];
    output += "{\"name\":\"" + escape_json(gate.name) + "\",\"passed\":";
    output += gate.passed ? "true" : "false";
    output += ",\"first_divergence\":";
    if (gate.first_divergence == no_divergence) output += "-1";
    else output += std::to_string(gate.first_divergence);
    output += ",\"expected_token\":" + std::to_string(gate.expected_token);
    output += ",\"actual_token\":" + std::to_string(gate.actual_token);
    output += ",\"expected_text\":\"" + escape_json(gate.expected_text);
    output += "\",\"actual_text\":\"" + escape_json(gate.actual_text);
    output += "\",\"digest\":\"" + gate.digest + "\",\"detail\":\"";
    output += escape_json(gate.detail) + "\"}";
  }
  output += "]}";
  return output;
}

IdentityReport IdentityChecker::run() {
  IdentityReport report;
  engine_.reset();
  constexpr std::size_t token_count = 48;
  const std::string prompt = "identity-check prompt";

  const Generation solo_first = engine_.generate_solo(prompt, token_count);
  const Generation solo_second = engine_.generate_solo(prompt, token_count);
  report.gates.push_back(compare_generation("SoloRepeat", solo_first, solo_second));

  const std::vector<std::string> prompts{
      "batch prompt alpha", "batch prompt beta", "batch prompt gamma", "batch prompt delta"};
  std::vector<Generation> solo_generations;
  solo_generations.reserve(prompts.size());
  for (const std::string& item : prompts) solo_generations.push_back(engine_.generate_solo(item, token_count));
  const std::vector<Generation> batch_generations = engine_.generate_batch(prompts, token_count);
  GateResult batch_gate;
  batch_gate.name = "SoloVsBatchC4";
  std::string batch_digest_input;
  for (std::size_t slot = 0; slot < prompts.size(); ++slot) {
    const GateResult item = compare_generation("batch-item", solo_generations[slot], batch_generations[slot]);
    batch_digest_input += batch_generations[slot].sse_transcript;
    if (!item.passed && batch_gate.passed == false && batch_gate.first_divergence == no_divergence) {
      batch_gate.first_divergence = slot * token_count + item.first_divergence;
      batch_gate.expected_token = item.expected_token;
      batch_gate.actual_token = item.actual_token;
      batch_gate.expected_text = item.expected_text;
      batch_gate.actual_text = item.actual_text;
      batch_gate.detail = "batch item " + std::to_string(slot) + ": " + item.detail;
    }
  }
  batch_gate.passed = batch_gate.first_divergence == no_divergence;
  batch_gate.digest = sha256(batch_digest_input);
  report.gates.push_back(std::move(batch_gate));

  const Generation before_batch = engine_.generate_solo("lifecycle isolation", token_count);
  const std::vector<std::string> lifecycle_prompts{"one", "two", "three", "four"};
  (void)engine_.generate_batch(lifecycle_prompts, token_count);
  const Generation after_batch = engine_.generate_solo("lifecycle isolation", token_count);
  report.gates.push_back(compare_generation("SoloAfterBatch", before_batch, after_batch));

  std::string long_prompt;
  long_prompt.reserve(32768);
  for (std::size_t i = 0; i < 4096; ++i) long_prompt += "prefill segment ";
  const Generation long_first = engine_.generate_solo(long_prompt, 64);
  const Generation long_second = engine_.generate_solo(long_prompt, 64);
  report.gates.push_back(compare_generation("LongPromptPrefill", long_first, long_second));

  report.passed = true;
  for (const GateResult& gate : report.gates) report.passed = report.passed && gate.passed;
  return report;
}

bool IdentityChecker::save_ref(const std::string& path, const IdentityReport& report,
                              std::string* diagnostic) {
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  if (!output) {
    if (diagnostic) *diagnostic = "unable to open reference for writing";
    return false;
  }
  output << report.to_json();
  if (!output) {
    if (diagnostic) *diagnostic = "unable to write reference";
    return false;
  }
  return true;
}

bool IdentityChecker::compare_ref(const std::string& path, const IdentityReport& report,
                                  std::string* diagnostic) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    if (diagnostic) *diagnostic = "unable to open reference for reading";
    return false;
  }
  const std::string json((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  bool expected_report_passed = false;
  if (!extract_root_passed(json, expected_report_passed) || expected_report_passed != report.passed) {
    if (diagnostic) *diagnostic = "reference report pass status differs";
    return false;
  }
  for (const GateResult& gate : report.gates) {
    std::string expected;
    if (!extract_digest(json, gate.name, expected)) {
      if (diagnostic) *diagnostic = "reference is missing gate " + gate.name;
      return false;
    }
    bool expected_passed = false;
    if (!extract_gate_passed(json, gate.name, expected_passed) || expected_passed != gate.passed) {
      if (diagnostic) *diagnostic = "pass status mismatch for gate " + gate.name;
      return false;
    }
    if (expected != gate.digest) {
      if (diagnostic) *diagnostic = "digest mismatch for gate " + gate.name;
      return false;
    }
  }
  return true;
}

}  // namespace ledger::identity
