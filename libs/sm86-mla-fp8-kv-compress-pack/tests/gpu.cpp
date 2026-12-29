#include "cases.hpp"
#include "../support/cuda.hpp"

#include <cstring>
#include <string_view>

namespace {

void resources() {
    cudaFuncAttributes attr{};
    CUDA_CHECK(mla::writer_attributes(&attr));
    std::printf("Registers %d, local bytes %zu, max threads %d\n",
                attr.numRegs, attr.localSizeBytes, attr.maxThreadsPerBlock);
    CHECK(attr.localSizeBytes == 0);
    CHECK(attr.maxThreadsPerBlock >= 1024);
}

void invalid() {
    // Validation must return before dispatch, even on hosts without a GPU.
    mla::Row row{};
    mla::Slot slot{};
    unsigned next = 0;
    CHECK(mla::pack_async(nullptr, 1, &slot, 1, &next, nullptr) == cudaErrorInvalidValue);
    CHECK(mla::pack_async(&row, 1, nullptr, 1, &next, nullptr) == cudaErrorInvalidValue);
    CHECK(mla::pack_async(&row, 1, &slot, 1, nullptr, nullptr) == cudaErrorInvalidValue);
    CHECK(mla::pack_async(&row, 1, &slot, 0, &next, nullptr) == cudaErrorInvalidValue);
    CHECK(mla::pack_async(&row, 0, &slot, 1, &next, nullptr) == cudaErrorInvalidValue);
    CHECK(mla::pack_async(&row, 9, &slot, 1, &next, nullptr) == cudaErrorInvalidValue);
}

void compare(bool capture) {
    constexpr unsigned max_capacity = 13;
    std::array<mla::Row, mla::max_rows> rows{};
    std::array<mla::Slot, max_capacity + 2> expected{}, actual{};
    gpu::Buffers device(static_cast<unsigned>(expected.size()));
    const auto stream = device.stream;
    for (unsigned capacity : {1u, 3u, 7u, 8u, max_capacity}) {
        std::memset(expected.data(), 0x5a, sizeof(expected));
        std::uint32_t cursor = UINT32_MAX;
        CUDA_CHECK(cudaMemcpyAsync(device.ring, expected.data(), sizeof(expected),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(device.next, &cursor, sizeof(cursor), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (unsigned m = 1; m <= mla::max_rows; ++m) {
            auto append = [&] {
                CUDA_CHECK(mla::pack_async(device.rows, m, device.ring + 1, capacity, device.next, stream));
            };
            auto exercise = [&](auto launch) {
                for (unsigned step = 0; step < 6; ++step) {
                    for (unsigned i = 0; i < m; ++i) {
                        const auto seed = (step * 8 + m) * 8 + i;
                        rows[i] = step == 2 ? cases::wide(seed) : cases::sample(seed);
                    }
                    if (step == 1) rows[m - 1] = cases::special();
                    if (step == 3) rows[m - 1] = cases::ties();
                    if (step == 4) rows[m - 1] = {};
                    if (step == 5) rows[m - 1] = cases::tiny();
                    CHECK(mla::pack(std::span(rows).first(m), std::span(expected).subspan(1, capacity), cursor));
                    CUDA_CHECK(cudaMemcpyAsync(device.rows, rows.data(), m * sizeof(mla::Row),
                                               cudaMemcpyHostToDevice, stream));
                    launch();
                    std::uint32_t observed = 0;
                    CUDA_CHECK(cudaMemcpyAsync(actual.data(), device.ring, sizeof(actual),
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(&observed, device.next, sizeof(observed),
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    CHECK(observed == cursor);
                    if (std::memcmp(expected.data(), actual.data(), sizeof(actual)) != 0) {
                        std::fprintf(stderr, "Slot mismatch at capacity %u, M %u, step %u\n",
                                     capacity, m, step);
                        std::exit(EXIT_FAILURE);
                    }
                }
            };
            if (capture) {
                gpu::Graph replay(stream, append);
                std::size_t nodes = 0;
                CUDA_CHECK(cudaGraphGetNodes(replay.graph, nullptr, &nodes));
                CHECK(nodes == 1);
                exercise([&] { CUDA_CHECK(cudaGraphLaunch(replay.exec, stream)); });
            } else {
                exercise(append);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view test = argv[1];
    if (test == "invalid") {
        invalid();
        return EXIT_SUCCESS;
    }
    if (!gpu::select_device()) return 77;
    resources();
    if (test == "parity") compare(false);
    else if (test == "graph") compare(true);
    else CHECK(test == "resources");
}
