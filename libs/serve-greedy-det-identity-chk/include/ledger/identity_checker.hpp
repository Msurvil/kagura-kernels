#pragma once

#include "ledger/mock_engine.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace ledger::identity {

struct GateResult {
  std::string name;
  bool passed = false;
  std::size_t first_divergence = static_cast<std::size_t>(-1);
  std::uint32_t expected_token = 0;
  std::uint32_t actual_token = 0;
  std::string expected_text;
  std::string actual_text;
  std::string digest;
  std::string detail;
};

struct IdentityReport {
  bool passed = false;
  std::vector<GateResult> gates;

  std::string to_json() const;
};

class IdentityChecker {
 public:
  explicit IdentityChecker(MockEngine& engine) : engine_(engine) {}

  IdentityReport run();
  static bool save_ref(const std::string& path, const IdentityReport& report,
                       std::string* diagnostic = nullptr);
  static bool compare_ref(const std::string& path, const IdentityReport& report,
                          std::string* diagnostic = nullptr);

 private:
  MockEngine& engine_;
};

}  // namespace ledger::identity
