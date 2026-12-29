#include "check.hpp"

#include <prefill/memory_model.hpp>

int main() {
    prefill::MemoryModel model{
        .fixed_bytes = 1000,
        .hidden_bytes_per_token = 7,
        .qkv_bytes_per_token = 11,
        .mlp_act_bytes_per_token = 13,
        .moe_dispatch_bytes_per_token = 17,
        .logits_tail_bytes_per_token = 19,
        .attention_bytes = 5,
        .kv_page_tokens = 16,
        .kv_page_bytes = 4096,
    };
    const auto flash = prefill::estimate_peak(model, 31, 18);
    CHECK(flash.status == prefill::Status::ok);
    CHECK(flash.memory.activation_bytes == 1206);
    CHECK(flash.memory.attention_workspace_bytes == 90);
    CHECK(flash.memory.scratch_bytes == 1296);
    CHECK(flash.memory.kv_growth_bytes == 8192);
    CHECK(flash.memory.peak_bytes == 10488);

    model.attention = prefill::AttentionMode::materialized;
    const auto scores = prefill::estimate_peak(model, 31, 18);
    CHECK(scores.status == prefill::Status::ok);
    CHECK(scores.memory.activation_bytes == 1206);
    CHECK(scores.memory.attention_workspace_bytes == 4410);
    CHECK(scores.memory.scratch_bytes == 5616);
    CHECK(scores.memory.kv_growth_bytes == 8192);
    CHECK(scores.memory.peak_bytes == 14808);

    CHECK(prefill::estimate_peak(model, 0, 0).memory.peak_bytes == 1000);
    CHECK(prefill::estimate_peak(model, 0, 1).memory.kv_growth_bytes == 4096);
    CHECK(prefill::estimate_peak(model, 1, 15).memory.kv_growth_bytes == 0);
    CHECK(prefill::estimate_peak(model, 1, 16).memory.kv_growth_bytes == 4096);
    CHECK(prefill::estimate_peak(model, 16, 16).memory.kv_growth_bytes == 4096);
    CHECK(prefill::estimate_peak(model, 16, 17).memory.kv_growth_bytes == 8192);
    model.kv_page_tokens = 7;
    CHECK(prefill::estimate_peak(model, 9, 33).memory.kv_growth_bytes == 4 * 4096);
    CHECK(prefill::estimate_peak(model, 9, 34).memory.kv_growth_bytes == 5 * 4096);
}
