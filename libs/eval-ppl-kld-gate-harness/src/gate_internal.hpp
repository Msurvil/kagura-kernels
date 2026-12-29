#pragma once

#include "ppl_gate/gate.hpp"

namespace ppl_gate::detail {

void validate_suite(const Suite& suite);
Check assess(Rule rule, const Summary& summary, KlMode mode);

}  // namespace ppl_gate::detail
