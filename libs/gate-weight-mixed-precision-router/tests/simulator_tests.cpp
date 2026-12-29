#include "mixed_router/simulator.hpp"
#include "test.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <sstream>

namespace {
using namespace mixed_router;

void generator() {
    SyntheticConfig config{{128, 3, 2, 4, 16}, 123, 1.5, 1};
    const auto trace = make_synthetic_trace(config);
    trace.validate();
    CHECK(trace == make_synthetic_trace(config));
    for (std::size_t r = 0; r < config.shape.rounds; ++r) {
        for (std::size_t l = 0; l < config.shape.layers; ++l) {
            auto view = trace.layer(r, l);
            const auto ids = trace.layer(0, l).expert_ids;
            CHECK(std::equal(ids.begin(), ids.end(), view.expert_ids.begin()));
            for (std::size_t t = 0; t < config.shape.tokens; ++t) {
                const auto start = t * view.top_k;
                double sum = 0;
                for (std::size_t i = start; i < start + view.top_k; ++i) {
                    CHECK(view.gate_weights[i] > 0);
                    if (i != start) {
                        CHECK(view.gate_weights[i - 1] >= view.gate_weights[i]);
                    }
                    for (std::size_t j = start; j < i; ++j) {
                        CHECK(ids[j] != ids[i]);
                    }
                    sum += view.gate_weights[i];
                }
                CHECK(std::abs(sum - 1) < 1e-6);
            }
        }
    }
    config.correlation = 0;
    const auto fresh = make_synthetic_trace(config);
    CHECK(fresh.expert_ids != trace.expert_ids);
    std::size_t hot = 0, cold = 0;
    for (std::size_t r = 0; r < config.shape.rounds; ++r) {
        for (auto id : fresh.layer(r, 0).expert_ids) {
            hot += id == 0;
            cold += id == 15;
        }
    }
    CHECK(hot > 4 * cold);
    config.correlation = 1.1;
    expect_error([&] { (void)make_synthetic_trace(config); });
    config.correlation = 0;
    config.shape.top_k = 17;
    expect_error([&] { (void)make_synthetic_trace(config); });
}

struct TempFile {
    std::filesystem::path path;
    ~TempFile() {
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
};

void trace_round_trip() {
    const TempFile file{"round_trip.gwmr"};
    const auto trace = make_synthetic_trace({{3, 2, 4, 8, 70}});
    save_binary_trace(trace, file.path);
    CHECK(std::filesystem::file_size(file.path) == 28 + 4 * 2 + 8 * 3 * 2 * 4 * 8);
    CHECK(load_binary_trace(file.path) == trace);
    std::ifstream in(file.path, std::ios::binary);
    const unsigned char header[]{'G','W','M','R', 1,0,0,0, 3,0,0,0, 2,0,0,0,
                                 4,0,0,0, 8,0,0,0, 70,0,0,0};
    for (auto b : header) {
        CHECK(in.get() == b);
    }
    expect_error([&] { (void)trace.layer(3, 0); });
    expect_error([&] { (void)trace.layer(1, 2); });
}

void trace_rejection() {
    const TempFile file{"invalid_trace.gwmr"};
    const Trace trace{{1, 1, 1, 1, 2}, {1}, {0}, {0.5f}};
    const auto rejected = [&] { expect_error([&] { (void)load_binary_trace(file.path); }); };
    save_binary_trace(trace, file.path);
    std::filesystem::resize_file(file.path, 39);
    rejected();
    std::filesystem::resize_file(file.path, 41);
    rejected();
    const auto corrupt = [&](int offset, const char* four) {
        save_binary_trace(trace, file.path);
        std::fstream out(file.path, std::ios::in | std::ios::out | std::ios::binary);
        out.seekp(offset);
        out.write(four, 4);
        out.close();
        CHECK(out);
        rejected();
    };
    corrupt(0, "junk");
    corrupt(4, "\2\0\0\0");
    corrupt(8, "\xff\xff\xff\xff");
    corrupt(12, "\0\0\0\0");
    corrupt(28, "\0\0\x80\x7f"); // +infinity
    corrupt(32, "\2\0\0\0");
    corrupt(36, "\0\0\xc0\x7f"); // NaN
    Trace bad = trace;
    bad.shape = {0xffffffffU, 0xffffffffU, 0xffffffffU, 1, 1};
    expect_error([&] { bad.validate(); });
    bad = trace;
    bad.expert_ids.clear();
    expect_error([&] { save_binary_trace(bad, file.path); });
}

constexpr double gib = 1073741824.0;
const Trace example{{2, 2, 1, 2, 2}, {1, 3}, {0, 1, 0, 1, 0, 1, 0, 1},
                    {0.75f, 0.25f, 0.5f, 0.5f, 0.5f, 0.5f, 0.25f, 0.75f}};
const ReplayModel model{{0, 0, 1, 0}, 1U << 30, 1U << 29, 1U << 28, 0.5, 8, 2, 0.25};

void replay_metrics() {
    // VRAM holds (layer 1, expert 1). RAM high holds (1,0) and (0,0).
    // Across two rounds this yields 3 RAM_HI, 2 RAM_LO, 1 NVMe and 2 VRAM.
    const auto row = replay(example, {1, 1, 0.5f}, model);
    CHECK(near(row.hi_mass_coverage, 3.0 / 4));
    CHECK(near(row.kld_reduction, 6.5 / 8));
    CHECK(row.ddr5_bytes_per_round == gib);
    CHECK(row.nvme_bytes_per_round == gib / 8);
    CHECK(near(row.ms_per_round, 188));
    const auto low = replay(example, {0, 0, 0}, model);
    CHECK(low.hi_mass_coverage == 0 && low.kld_reduction == 0);
    CHECK(low.ddr5_bytes_per_round == gib / 2 && low.nvme_bytes_per_round == gib / 2);
    const auto high = replay(example, {4, 0, 1}, model);
    CHECK(high.hi_mass_coverage == 1 && high.kld_reduction == 1);
    CHECK(high.ddr5_bytes_per_round == 0 && high.nvme_bytes_per_round == 0);
    CHECK(high.ms_per_round == 0.5);
    const Trace zero{{1, 1, 1, 1, 1}, {0}, {0}, {0}};
    const auto empty = replay(zero, {4, 0, 0});
    CHECK(empty.hi_mass_coverage == 0 && empty.kld_reduction == 0);
    auto invalid = model;
    invalid.nvme_gib_per_s = 0;
    expect_error([&] { (void)replay(example, {1, 1, 1}, invalid); });
    expect_error([&] { (void)replay(example, {-1, 1, 1}); });
    expect_error([&] { (void)replay(example, {1, 1, std::numeric_limits<float>::quiet_NaN()}); });
}

void placement() {
    // The more sensitive second layer wins both of the first two slots.
    const auto one = replay(example, {1.99, 0.49, 0}, model);
    CHECK(one.hi_mass_coverage == 1.25 / 4 && one.kld_reduction == 3.75 / 8);
    const auto two = replay(example, {2, 0, 1}, model);
    CHECK(two.hi_mass_coverage == 0.5 && two.kld_reduction == 0.75);
    CHECK(two.ddr5_bytes_per_round == gib / 2 && two.nvme_bytes_per_round == 0);
    auto capped = model;
    capped.policy.max_hi_ram_fetches_per_layer = 0;
    CHECK(replay(example, {2, 8, 0}, capped).hi_mass_coverage == two.hi_mass_coverage);
    const Trace sparse{{1, 2, 1, 1, 130}, {1, 3}, {64, 129}, {1, 1}};
    const auto row = replay(sparse, {1, 0, 0}, model);
    CHECK(row.hi_mass_coverage == 0.5 && row.kld_reduction == 0.75);
}

void test_sweep() {
    const auto trace = make_synthetic_trace({{12, 5, 3, 8, 67}});
    const double vram[]{0, 0.25, 0.5, 1, 2, 10};
    const double ram[]{0, 0.5, 2};
    const float tau[]{0.9f, 0.2f, 0.1f, 0};
    const auto rows = sweep(trace, vram, ram, tau);
    CHECK(rows.size() == std::size(vram) * std::size(ram) * std::size(tau));
    std::size_t index = 0;
    for (double v : vram) {
        for (double r : ram) {
            for (float t : tau) {
                const auto& row = rows[index];
                CHECK(row == replay(trace, {v, r, t}));
                CHECK(row.hi_mass_coverage >= 0 && row.hi_mass_coverage <= 1);
                if (t != tau[0]) {
                    CHECK(row.hi_mass_coverage >= rows[index - 1].hi_mass_coverage);
                }
                if (v != vram[0]) {
                    const auto& prev = rows[index - std::size(ram) * std::size(tau)];
                    CHECK(row.hi_mass_coverage >= prev.hi_mass_coverage);
                    CHECK(row.kld_reduction >= prev.kld_reduction);
                }
                ++index;
            }
        }
    }
}

void pareto() {
    const SimulationResult a{{1, 2, 0}, 0.5, 0.5, 10, 10, 10};
    auto tied = a;
    tied.config.ram_hi_budget_gib = 4;
    CHECK(!dominates(a, tied) && !dominates(tied, a));
    auto better = a;
    better.hi_mass_coverage = std::nextafter(0.5, 1.0);
    CHECK(dominates(better, a));
    auto trade = a;
    trade.ms_per_round = 9;
    trade.kld_reduction = 0.4;
    CHECK(!dominates(trade, a) && !dominates(a, trade));
    auto ddr = a;
    ddr.ddr5_bytes_per_round = 11;
    auto disk = a;
    disk.nvme_bytes_per_round = 11;
    CHECK(dominates(a, ddr) && dominates(a, disk));
    const SimulationResult rows[]{trade, ddr, a, disk, tied};
    CHECK(pareto_frontier(rows) == std::vector<SimulationResult>{trade, a, tied});
    const SimulationResult more[]{a, trade, tied, better};
    CHECK(pareto_frontier(more) == std::vector<SimulationResult>{trade, better});
    CHECK(pareto_frontier({}).empty());
}

void csv() {
    const SimulationResult rows[]{{{1, 2, 0.1f}, 0.25, 0.5, 10, 20, 0.125}};
    std::ostringstream out;
    write_csv(out, rows);
    CHECK(out.str() == "vram_hi_budget_gib,ram_hi_budget_gib,tau_gate,hi_mass_coverage,"
                       "kld_reduction,ddr5_bytes_per_round,nvme_bytes_per_round,ms_per_round\n"
                       "1,2,0.1,0.25,0.5,10,20,0.125\n");
    out.setstate(std::ios::badbit);
    expect_error([&] { write_csv(out, rows); });
}
} // namespace

int main(int argc, char** argv) {
    return run_test(argc, argv, {
        {"generator", generator}, {"trace_round_trip", trace_round_trip},
        {"trace_rejection", trace_rejection}, {"replay_metrics", replay_metrics},
        {"placement", placement}, {"sweep", test_sweep}, {"pareto", pareto}, {"csv", csv}
    });
}
