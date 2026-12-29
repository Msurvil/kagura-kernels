#include "test_support.hpp"

int main() {
    using Status = dm::Status;
    constexpr dm::Config c{9, 11, 10, 2, 6, 2, 8};
    tests::Example<float> ex(c);
    std::fill(ex.out.begin(), ex.out.end(), 42.0f);
    std::fill(ex.gold.begin(), ex.gold.end(), 42.0);
    ex.work.fill(56.0f);
    const auto q = std::span(ex.q);
    const auto out = std::span(ex.out);
    const auto kv = ex.cache();
    auto work = ex.scratch();
    const auto original_q = ex.q;
    tests::check(work.size() == 32, "two padded rows");
    auto single = c;
    single.num_kv_heads = 6;
    tests::check(dm::scratch_floats(single) == 16, "one padded row");

    const auto invalid = [&](dm::Config bad) {
        tests::check(dm::scratch_floats(bad) == 0, "bad configuration accepted");
        tests::check(dm::attention_forward(bad, q, kv, out, work) == Status::invalid_config,
                     "forward missed invalid config");
        tests::check(dm::attention_reference(bad, q, kv, ex.gold) == Status::invalid_config,
                     "reference missed invalid config");
    };
    for (auto field : {&dm::Config::window, &dm::Config::capacity, &dm::Config::query_tokens,
                       &dm::Config::num_q_heads, &dm::Config::num_kv_heads, &dm::Config::head_dim}) {
        auto bad = c;
        bad.*field = 0;
        invalid(bad);
        bad.*field = std::numeric_limits<std::size_t>::max();
        invalid(bad);
    }
    invalid({385, 385, 0, 1, 1, 1, 1});
    invalid({8, 7, 0, 1, 1, 1, 1});
    invalid({8, 8, 8, 1, 1, 1, 1});
    invalid({8, 8, 0, 9, 1, 1, 1});
    invalid({8, 8, 0, 1, 7, 2, 1});
    invalid({8, 8, 0, 1, 1, 1, 1, static_cast<dm::Mask>(23)});
    tests::check(dm::attention_forward(c, q, kv, out, work, static_cast<dm::ExpMode>(18))
                     == Status::invalid_config, "bad exponential mode");
    tests::check(dm::attention_forward(c, q.first(q.size() - 1), kv, out, work)
                     == Status::insufficient_buffer, "short Q");
    tests::check(dm::attention_forward(c, q, kv, out.first(out.size() - 1), work)
                     == Status::insufficient_buffer, "short output");
    tests::check(dm::attention_reference(c, q, kv, std::span(ex.gold).subspan(1))
                     == Status::insufficient_buffer, "short reference output");
    auto clipped = kv;
    clipped.keys = kv.keys.subspan(1);
    tests::check(dm::attention_forward(c, q, clipped, out, work)
                     == Status::insufficient_buffer, "short K");
    clipped = kv;
    clipped.values = kv.values.subspan(1);
    tests::check(dm::attention_forward(c, q, clipped, out, work)
                     == Status::insufficient_buffer, "short V");

    tests::check(dm::attention_forward(c, q, kv, out, work.first(work.size() - 1))
                     == Status::insufficient_scratch, "short workspace");
    tests::check(dm::attention_forward(c, q, kv, out, std::span(ex.work).subspan(1))
                     == Status::misaligned_scratch, "unaligned workspace");
    tests::check(dm::attention_forward(c, q, kv, q, work)
                     == Status::overlapping_buffers, "Q and output overlap");
    tests::check(dm::attention_forward(c, q, kv, std::span(ex.k).subspan(1), work)
                     == Status::overlapping_buffers, "partial overlap with keys");
    tests::check(dm::attention_forward(c, q, kv, std::span(ex.work).subspan(31), work)
                     == Status::overlapping_buffers, "workspace and output overlap");
    tests::check(dm::attention_forward(c, ex.work, kv, out, work)
                     == Status::overlapping_buffers, "workspace and Q overlap");
    tests::check(ex.q == original_q, "input changed on error");
    tests::check(std::all_of(ex.work.begin(), ex.work.end(), [](float x) { return x == 56; }),
                 "workspace changed on error");
    tests::check(std::all_of(ex.out.begin(), ex.out.end(), [](float x) { return x == 42; }),
                 "output changed on error");
    tests::check(std::all_of(ex.gold.begin(), ex.gold.end(), [](double x) { return x == 42; }),
                 "reference output changed on error");
}
