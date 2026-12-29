#include "check.hpp"
#include "draft_overlap/model.hpp"

int main() {
    draft_overlap::Costs c;
    c.wddm_launch_us = 8.0;
    c.wddm_sync_us = 4.0;
    c.cpu_threads = 4;
    const draft_overlap::LayerModel model(8, c);
    const auto split = model.layer(3);
    test::require(split.k_gpu == 5 && split.k_cpu == 3);
    test::near(split.gpu_us, 3.0 + 8.0 + 5.0 * 2.0 + 4.0);
    test::near(split.cpu_us, 1.0 + 3.0 * 6.0 + 1.5 + 3.0 * 0.5);
    test::near(split.overlap_us(), 25.0);
    test::near(split.serial_us(), 47.0);
    test::near(split.exposed_cpu_us(), 0.0);

    test::near(model.layer(0).cpu_us, 0.0);
    test::near(model.layer(0).gpu_us, 31.0);
    test::near(model.layer(8).gpu_us, 0.0);
    test::near(model.layer(8).cpu_us, 54.5);
    test::near(model.layer(8).exposed_cpu_us(), 54.5);
    test::near(model.layer(4).overlap_us(), 28.5);
    test::near(model.layer(4).exposed_cpu_us(), 5.5);

    c.cpu_threads = 8;
    const draft_overlap::LayerModel faster(8, c);
    test::near(faster.layer(3).cpu_us, 13.0);
    test::near(faster.layer(3).gpu_us, split.gpu_us);
    test::near(faster.layer(3).overlap_us(), split.overlap_us());
    const draft_overlap::LayerModel native(8);
    test::near(native.layer(3).cpu_us, faster.layer(3).cpu_us);
    test::near(native.layer(3).gpu_us, 13.0);
    test::near(native.layer(3).exposed_cpu_us(), 0.0);
    test::near(native.layer(3).serial_us() / native.layer(3).overlap_us(), 2.0);
}
