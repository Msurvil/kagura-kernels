#include "check.hpp"
#include "../bench/workload.hpp"

#include <utility>

int main() {
    for (const auto seed : {0U, 19U, 0xC001D00DU, 0xFFFFFFFFU}) {
        auto batch = workload::generate(seed, 2048);
        const ga::Verifier verifier(std::move(batch.graph));
        std::size_t accepted = 0;
        for (const auto& candidate : batch.cases) {
            const auto verdict = verifier.check(candidate.op, {0, 1});
            if (verdict.safe() != candidate.expected) {
                std::fprintf(stderr, "seed=%u op=%zu reason=%s\n", seed, candidate.op.index,
                             ga::describe(verdict.reason).data());
            }
            CHECK(verdict.safe() == candidate.expected);
            CHECK(verdict.safe() || verdict.byte < 32);
            accepted += verdict.safe();
        }
        CHECK(accepted > 0 && accepted < batch.cases.size());
    }
    return 0;
}
