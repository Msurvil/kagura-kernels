#include "support.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace tp = traj_packer;

int main() {
    using enum tp::Role;
    checks::Record a(21, 8);
    a.turns = {{system, 0, 2}, {user, 2, 4}, {assistant, 4, 9}, {tool, 9, 11},
               {assistant, 11, 14}, {user, 14, 17}, {assistant, 17, 21}};
    a.blocks = {{5, 8}, {11, 13}};
    checks::Record b(17, 9);
    checks::Recorder recorder;
    tp::Config config;
    config.window_size = 2;
    config.pad_id = a.tokens.front(); // A real token can also have the padding value.
    tp::Pipeline pipeline(config, recorder);
    pipeline.push(b.view());
    pipeline.push(a.view());
    CHECK(pipeline.finish().accepted_tokens == 38);
    CHECK(recorder.bins.size() == 1);
    const auto& snapshot = recorder.bins.front();
    const auto bin = snapshot.view();
    CHECK(snapshot.sources == std::vector<tp::Document>{{8, 1}, {9, 0}});
    CHECK(snapshot.prefix == std::vector<std::uint32_t>{0, 21, 38});
    CHECK(bin.input_ids.size() == 4096 && bin.position_ids.size() == 4096);
    CHECK(bin.doc_ids.size() == 4096 && bin.loss_mask.size() == 4096);
    for (std::size_t i = 0; i < 4096; ++i) {
        const auto token = i < 21 ? a.tokens[i] : i < 38 ? b.tokens[i - 21] : config.pad_id;
        CHECK(bin.input_ids[i] == token);
        CHECK(bin.position_ids[i] == (i < 21 ? i : i < 38 ? i - 21 : 0));
        CHECK(bin.doc_ids[i] == (i < 21 ? 0 : i < 38 ? 1 : -1));
        const bool assistant = (i >= 4 && i < 9) || (i >= 11 && i < 14) ||
                               (i >= 17 && i < 21) || (i >= 22 && i < 38);
        CHECK(bin.loss_mask[i] == static_cast<std::uint8_t>(assistant));
        for (std::size_t j = 0; j < 4096; ++j) {
            const bool same_doc = (i < 21 && j < 21) ||
                                  (i >= 21 && i < 38 && j >= 21 && j < 38);
            CHECK(bin.can_attend(i, j) == (same_doc && j <= i));
        }
    }
    CHECK(!bin.can_attend(4096, 0));
    CHECK(!bin.can_attend(0, std::numeric_limits<std::size_t>::max()));
    return 0;
}
