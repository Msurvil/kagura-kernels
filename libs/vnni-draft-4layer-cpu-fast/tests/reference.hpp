#pragma once
#include <vnni_draft/draft.hpp>

// Dense logits for every input in sequence. With q8=true, round-trip each
// activation through Q8 while retaining floating point matrix arithmetic.
std::vector<std::vector<float>> reference(const vnni_draft::Model& model,
                                         std::span<const std::uint32_t> tokens,
                                         bool q8);
void audit_allocations();
