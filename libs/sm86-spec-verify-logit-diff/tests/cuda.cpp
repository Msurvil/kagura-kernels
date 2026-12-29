// SPDX-License-Identifier: MIT
#include "cases.hpp"
#include "../support/device.hpp"
#include <string_view>

namespace {

using namespace cases;
using device::require;

void compare(Batch b) {
    CHECK(verify(b));
    device::Fixture gpu(b);
    require(launch(gpu.batch));
    std::vector<Result> got(b.batch_size);
    gpu.read(got.data());
    for (int i = 0; i < b.batch_size; ++i) {
        if (got[i] == b.results[i]) continue;
        std::fprintf(stderr, "Mismatch at B=%d M=%d V=%d item=%d\n",
                     b.batch_size, b.steps, b.vocab_size, i);
        CHECK(got[i] == b.results[i]);
    }
}

void parity(Mode mode) {
    for (auto format : {Format::logits, Format::probabilities}) {
        for (int m = 1; m <= 8; ++m) {
            for (int v : {1, 2, 31, 32, 33, 191, 257, 4099, 32768}) {
                Data d(13, m, v);
                fill_parity(d, mode, format);
                auto b = d.batch(mode, format);
                if (v % 2) b.slots = d.slots.data();
                compare(b);
            }
        }
        Data edge(9, 5, 79);
        fill_parity(edge, mode, format);
        auto b = edge.batch(mode, format);
        b.slots = edge.slots.data();
        edge.slots[0] = 64;
        edge.slots[5] = edge.slots[6];
        edge.proposals[10] = -1;
        edge.proposals[15] = 79;
        edge.p(4, 0)[1] = std::numeric_limits<float>::quiet_NaN();
        edge.p(5, 0)[0] = std::numeric_limits<float>::infinity();
        std::fill_n(edge.p(6, 0), 79, format == Format::logits ? masked : 0.0f);
        edge.q(7, 0)[edge.proposals[35]] = format == Format::logits ? masked : 0.0f;
        compare(b);

        // Nontrivial acceptance ratios at every step, including later
        // positions, with noncontiguous streams and a partial final warp.
        if (mode == Mode::sample) {
            Data varied(2048, 5, 71);
            fill_parity(varied, mode, format);
            std::vector<std::uint64_t> ids(varied.size);
            for (int i = 0; i < varied.size; ++i) {
                ids[i] = 97ull * i;
                for (int j = 0; j < varied.m; ++j) {
                    const int x = varied.proposals[i * varied.m + j];
                    varied.q(i, j)[x] = format == Format::logits ? std::log(193.0f) : 193.0f;
                    varied.p(i, j)[x] = format == Format::logits ? std::log(120.0f) : 120.0f;
                }
            }
            b = varied.batch(mode, format);
            b.sequence_ids = ids.data();
            compare(b);
        }
    }
}

void graph() {
    cudaStream_t stream{};
    require(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (auto mode : {Mode::sample, Mode::greedy}) {
        Data d(3, 5, 33);
        for (int i = 0; i < d.size; ++i) {
            for (int j = 0; j < d.m; ++j) {
                d.q(i, j)[0] = d.q(i, j)[1] = 1;
                d.p(i, j)[0] = 1;
            }
            d.p(i, d.m)[32] = 1;
            d.p(i, d.m)[16] = 1;
        }
        auto b = d.batch(mode);
        std::array<std::uint64_t, 3> ids{1, 2, 3};
        b.sequence_ids = ids.data();
        device::Fixture gpu(b);
        require(launch(gpu.batch, stream));
        require(cudaStreamSynchronize(stream));
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        require(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        require(launch(gpu.batch, stream));
        require(cudaStreamEndCapture(stream, &graph));
        std::size_t nodes = 0;
        require(cudaGraphGetNodes(graph, nullptr, &nodes));
        CHECK(nodes == 1);
        cudaGraphNode_t node{};
        require(cudaGraphGetNodes(graph, &node, &nodes));
        cudaGraphNodeType type{};
        require(cudaGraphNodeGetType(node, &type));
        CHECK(type == cudaGraphNodeTypeKernel);
        require(cudaGraphInstantiate(&exec, graph, 0));
        for (int rejected : {5, 0, 3, 5}) {
            std::fill(d.proposals.begin(), d.proposals.end(), 0);
            if (rejected < 5) d.proposals[rejected] = 1;
            for (auto& id : ids) id += 3;
            gpu.update_inputs(b);
            require(cudaGraphLaunch(exec, stream));
            require(cudaStreamSynchronize(stream));
            CHECK(verify(b));
            std::vector<Result> got(d.size);
            gpu.read(got.data());
            CHECK(got == d.results && got[0].accepted_count == rejected);
        }
        require(cudaGraphExecDestroy(exec));
        require(cudaGraphDestroy(graph));
    }
    require(cudaStreamDestroy(stream));
}

void chi_square() {
    Data d(trials, 1, categories);
    for (auto format : {Format::probabilities, Format::logits}) {
        generate_trials(d, format);
        auto b = d.batch(Mode::sample, format);
        device::Fixture gpu(b);
        require(launch(gpu.batch));
        gpu.read(d.results.data());
        check_trials(d);
        const auto got = d.results;
        CHECK(verify(b));
        CHECK(got == d.results);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    CHECK(spec_verify::launch({}) == cudaErrorInvalidValue);
    if (!device::available()) return 77;
    device::require(spec_verify::check_kernels());
    const std::string_view name(argv[1]);
    if (name == "greedy") parity(spec_verify::Mode::greedy);
    else if (name == "sample") parity(spec_verify::Mode::sample);
    else if (name == "graph") graph();
    else if (name == "chi_square") chi_square();
    else if (name != "lmem") return 2;
}
