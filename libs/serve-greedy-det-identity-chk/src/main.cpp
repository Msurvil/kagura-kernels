#include "ledger/identity_checker.hpp"

#include <iostream>
#include <string>

using namespace ledger::identity;

int main(int argc, char** argv) {
  FaultConfig faults;
  std::string save_path;
  std::string compare_path;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--fault-batch-order") {
      faults.batch_order_perturbation = true;
    } else if (argument == "--fault-state-leak") {
      faults.state_leak_after_batch = true;
    } else if (argument == "--fault-jitter") {
      faults.floating_point_jitter = true;
    } else if (argument == "--save-ref" && index + 1 < argc) {
      save_path = argv[++index];
    } else if (argument == "--compare-ref" && index + 1 < argc) {
      compare_path = argv[++index];
    } else if (argument == "--help") {
      std::cout << "usage: serve_greedy_det_identity_chk [options]\n"
                   "  --save-ref PATH       write a compact reference snapshot\n"
                   "  --compare-ref PATH    compare gate digests with a snapshot\n"
                   "  --fault-batch-order   perturb the first batched token\n"
                   "  --fault-state-leak    leak batch state into the next solo call\n"
                   "  --fault-jitter        alternate a token on successive calls\n";
      return 0;
    } else {
      std::cerr << "unknown or incomplete option: " << argument << '\n';
      return 64;
    }
  }

  MockEngine engine(faults);
  const IdentityReport report = IdentityChecker(engine).run();
  std::cout << report.to_json() << '\n';
  std::string diagnostic;
  if (!save_path.empty() && !IdentityChecker::save_ref(save_path, report, &diagnostic)) {
    std::cerr << diagnostic << '\n';
    return 74;
  }
  if (!compare_path.empty() && !IdentityChecker::compare_ref(compare_path, report, &diagnostic)) {
    std::cerr << diagnostic << '\n';
    return 65;
  }
  return report.passed ? 0 : 1;
}
