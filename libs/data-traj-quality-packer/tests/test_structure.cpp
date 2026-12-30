#include "support.hpp"

#include <cstdint>
#include <limits>

namespace tp = traj_packer;

int main() {
    using enum tp::Role;
    const tp::Scorer scorer;
    checks::Record valid(32);
    valid.turns = {{system, 0, 1}, {user, 1, 5}, {assistant, 5, 10},
                   {tool, 10, 12}, {tool, 12, 16}, {assistant, 16, 32}};
    valid.blocks = {{5, 7}, {7, 8}, {16, 32}};
    CHECK(scorer.evaluate(valid.view()).accepted());

    const auto invalid_turns = [&scorer](const checks::Record& record) {
        const auto score = scorer.evaluate(record.view());
        CHECK(score.reasons == tp::Reason::bad_turns);
        CHECK(score.structure_bp == 0);
        CHECK(!score.repetition_bp.has_value());
    };
    auto record = valid;
    record.turns[1].begin = 2;
    invalid_turns(record);
    record = valid;
    record.turns[2].end = 5;
    invalid_turns(record);
    record = valid;
    record.turns[3].begin = 9;
    invalid_turns(record);
    record = valid;
    record.turns.back().end = 31;
    invalid_turns(record);
    record.turns.back().end = std::numeric_limits<std::uint32_t>::max();
    invalid_turns(record);
    record = valid;
    record.turns[2].role = system;
    invalid_turns(record);
    record.turns[2].role = static_cast<tp::Role>(251);
    invalid_turns(record);
    record.turns = {{assistant, 0, 32}};
    invalid_turns(record);
    record.turns = {{user, 0, 4}, {assistant, 4, 30}, {user, 30, 32}};
    invalid_turns(record);
    record.turns.clear();
    invalid_turns(record);

    record = valid;
    for (const auto block : {tp::CodeBlock{0, 1}, {3, 5}, {7, 11}, {8, 8}, {12, 15},
                             {20, 18}, {28, 33}, {32, 33}}) {
        record.blocks = {block};
        CHECK(scorer.evaluate(record.view()).reasons == tp::Reason::bad_code);
    }
    record.blocks = {{5, 9}, {8, 9}};
    CHECK(scorer.evaluate(record.view()).reasons == tp::Reason::bad_code);
    record.blocks = {{22, 23}, {5, 6}};
    CHECK(scorer.evaluate(record.view()).reasons == tp::Reason::bad_code);
    record.blocks.clear();
    CHECK(scorer.evaluate(record.view()).reasons == tp::Reason::missing_code);

    const tp::Trajectory empty{};
    const auto mask = scorer.evaluate(empty).reasons;
    CHECK(mask == (tp::Reason::bad_turns | tp::Reason::missing_code |
                   tp::Reason::no_tests | tp::Reason::too_short));
    return 0;
}
