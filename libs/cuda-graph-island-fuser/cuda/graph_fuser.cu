#include <cuda_runtime.h>

#include "graph_fuser.cuh"
#include "graph_fuser/operations.hpp"

#include <algorithm>
#include <new>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace graph_fuser {
namespace {

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + " failed (" + cudaGetErrorName(result) + ")");
    }
}

struct RoundInput {
    Parameters table;
    Word state[lane_count];
};

struct DeviceBuffers {
    RoundInput round;
    Word outbound[lane_count];
    Word inbound[lane_count];
};

struct PinnedBuffers {
    RoundInput inputs[2];
    Word staging[lane_count];
    Word result[lane_count];
};

static_assert(std::is_trivially_copyable_v<RoundInput>);
constexpr std::size_t frame_bytes = lane_count * sizeof(Word);

__global__ void post_kernel(DeviceBuffers* buffers, std::size_t row) {
    const auto lane = threadIdx.x;
    buffers->outbound[lane] = detail::post_word(buffers->round.state[lane],
                                               buffers->round.table.rows[row].post);
}

__global__ void pre_kernel(DeviceBuffers* buffers, std::size_t row) {
    const auto lane = threadIdx.x;
    buffers->round.state[lane] = detail::pre_word(buffers->inbound[lane],
                                                 buffers->round.table.rows[row].pre);
}

struct Command {
    StepKind kind{};
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    bool d2h{};
    std::size_t route_row{};
};

} // namespace

bool select_cuda_device() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver) {
        return false;
    }
    check(status, "device count");
    for (int index = 0; index < count; ++index) {
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties, index), "device properties");
        if (properties.major * 10 + properties.minor >= 86) {
            check(cudaSetDevice(index), "device selection");
            return true;
        }
    }
    return false;
}

struct CudaReplay::Impl {
    std::vector<Command> commands;
    cudaStream_t stream{};
    PinnedBuffers* host{};
    DeviceBuffers* device{};
    cudaGraphNode_t upload_node{};
    cudaMemcpy3DParms upload_params{};
    std::size_t active_slot{};
    enum class State { Idle, Submitting, Pending };
    State state = State::Idle;
    detail::Accounting accounting;

    ~Impl() {
        if (stream) {
            cudaStreamSynchronize(stream);
        }
        for (const auto& cmd : commands) {
            if (cmd.exec) {
                cudaGraphExecDestroy(cmd.exec);
            }
            if (cmd.graph) {
                cudaGraphDestroy(cmd.graph);
            }
        }
        if (device) {
            cudaFree(device);
        }
        if (host) {
            cudaFreeHost(host);
        }
        if (stream) {
            cudaStreamDestroy(stream);
        }
    }

    void copy(bool d2h) {
        if (d2h) {
            check(cudaMemcpyAsync(host->staging, device->outbound, frame_bytes,
                                  cudaMemcpyDeviceToHost, stream), "staging D2H");
        } else {
            check(cudaMemcpyAsync(device->inbound, host->staging, frame_bytes,
                                  cudaMemcpyHostToDevice, stream), "staging H2D");
        }
    }

    void capture_node(const Node& node) {
        if (const auto* kernel = std::get_if<KernelNode>(&node)) {
            if (kernel->kernel == Kernel::Post) {
                post_kernel<<<1, lane_count, 0, stream>>>(device, kernel->layer);
            } else {
                pre_kernel<<<1, lane_count, 0, stream>>>(device, kernel->layer - 1);
            }
            check(cudaGetLastError(), "captured kernel launch");
        } else {
            // validate_plan excludes host barriers from all captured steps.
            copy(std::holds_alternative<MemcpyD2H>(node));
        }
    }

    void inspect_capture(const Command& cmd, std::size_t expected_nodes, bool first) {
        std::size_t count = 0;
        check(cudaGraphGetNodes(cmd.graph, nullptr, &count), "captured node count");
        if (count != expected_nodes) {
            throw std::runtime_error("unexpected captured graph size");
        }
        if (!first) {
            return;
        }
        std::vector<cudaGraphNode_t> nodes(count);
        check(cudaGraphGetNodes(cmd.graph, nodes.data(), &count), "captured nodes");
        for (const auto node : nodes) {
            cudaGraphNodeType type{};
            check(cudaGraphNodeGetType(node, &type), "captured node type");
            if (type == cudaGraphNodeTypeMemcpy) {
                cudaMemcpy3DParms params{};
                check(cudaGraphMemcpyNodeGetParams(node, &params), "captured memcpy parameters");
                if (params.srcPtr.ptr == &host->inputs[0] && params.dstPtr.ptr == &device->round) {
                    upload_node = node;
                    upload_params = params;
                    return;
                }
            }
        }
        throw std::runtime_error("could not identify the captured parameter upload");
    }

    void capture(Command& cmd, const Dag& dag, const Step& step, bool first, bool last) {
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        try {
            if (first) {
                // The same graph node refreshes all indirect parameters and input state.
                check(cudaMemcpyAsync(&device->round, &host->inputs[0], sizeof(RoundInput),
                                      cudaMemcpyHostToDevice, stream), "capture round upload");
            }
            for (const auto id : step.nodes) {
                capture_node(dag.nodes[id]);
            }
            if (last) {
                check(cudaMemcpyAsync(host->result, device->round.state, frame_bytes,
                                      cudaMemcpyDeviceToHost, stream), "capture result download");
            }
        } catch (...) {
            cudaStreamEndCapture(stream, &cmd.graph);
            throw;
        }
        check(cudaStreamEndCapture(stream, &cmd.graph), "end capture");
        inspect_capture(cmd, step.nodes.size() + first + last, first);
        check(cudaGraphInstantiate(&cmd.exec, cmd.graph, 0ULL), "graph instantiation");
        accounting.instantiated();
    }

    void setup(const Dag& dag, const Plan& plan) {
        validate_plan(dag, plan);
        commands.resize(plan.steps.size());
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream creation");
        void* pinned = nullptr;
        check(cudaMallocHost(&pinned, sizeof(PinnedBuffers)), "pinned buffers");
        host = ::new (pinned) PinnedBuffers{};
        void* storage = nullptr;
        check(cudaMalloc(&storage, sizeof(DeviceBuffers)), "device buffers");
        device = static_cast<DeviceBuffers*>(storage);

        // A valid program starts with a kernel since only state and parameters
        // are initialized. Only graph kernels can change the final state.
        std::size_t last_graph = 0;
        for (std::size_t i = 0; i < plan.steps.size(); ++i) {
            if (plan.steps[i].kind == StepKind::Graph) {
                last_graph = i;
            }
        }
        for (std::size_t i = 0; i < plan.steps.size(); ++i) {
            const auto& step = plan.steps[i];
            auto& cmd = commands[i];
            cmd.kind = step.kind;
            switch (step.kind) {
            case StepKind::Graph:
                capture(cmd, dag, step, i == 0, i == last_graph);
                break;
            case StepKind::EagerCopy:
                cmd.d2h = std::holds_alternative<MemcpyD2H>(dag.nodes[step.nodes.front()]);
                break;
            case StepKind::Host:
                cmd.route_row = std::get<HostBarrier>(dag.nodes[step.nodes.front()]).layer;
                break;
            }
        }
        for (const auto& cmd : commands) {
            if (cmd.exec) {
                check(cudaGraphUpload(cmd.exec, stream), "graph upload");
            }
        }
        check(cudaStreamSynchronize(stream), "finish setup");
        accounting.finish_setup();
    }

    void select_input_slot(std::size_t slot) {
        if (state != State::Idle) {
            throw std::logic_error("cannot rebind an active input slot");
        }
        if (slot >= 2) {
            throw std::out_of_range("input slot must be 0 or 1");
        }
        if (slot == active_slot) {
            return;
        }
        auto params = upload_params;
        params.srcPtr.ptr = &host->inputs[slot];
        check(cudaGraphExecMemcpyNodeSetParams(commands.front().exec, upload_node, &params),
              "rebind parameter upload");
        active_slot = slot;
        ++accounting.stats.node_rebinds;
    }

    void submit(const Frame& input, const Parameters& params) {
        if (state != State::Idle) {
            throw std::logic_error("previous CUDA round is still active");
        }
        // If submission fails, keep the buffers reserved until destruction.
        state = State::Submitting;
        auto& upload = host->inputs[active_slot];
        upload.table = params;
        std::copy(input.begin(), input.end(), upload.state);
        auto& stats = accounting.stats;
        for (const auto& cmd : commands) {
            switch (cmd.kind) {
            case StepKind::Graph:
                check(cudaGraphLaunch(cmd.exec, stream), "graph launch");
                ++stats.launches;
                break;
            case StepKind::EagerCopy:
                copy(cmd.d2h);
                ++stats.eager_copies;
                break;
            case StepKind::Host:
                check(cudaStreamSynchronize(stream), "routing wait");
                ++stats.host_syncs;
                for (auto& value : host->staging) {
                    value = detail::route_word(value, upload.table.rows[cmd.route_row].route);
                }
                break;
            }
        }
        ++stats.parameter_uploads;
        state = State::Pending;
    }

    Frame finish() {
        if (state != State::Pending) {
            throw std::logic_error("no submitted CUDA round");
        }
        check(cudaStreamSynchronize(stream), "result wait");
        auto& stats = accounting.stats;
        ++stats.host_syncs;
        ++stats.rounds;
        Frame result{};
        std::copy_n(host->result, lane_count, result.begin());
        state = State::Idle;
        return result;
    }
};

CudaReplay::CudaReplay(const Dag& dag, const Plan& plan) : impl_(std::make_unique<Impl>()) {
    impl_->setup(dag, plan);
}

CudaReplay::~CudaReplay() = default;

Frame CudaReplay::replay(const Frame& input, const Parameters& params) {
    submit(input, params);
    return finish();
}

void CudaReplay::submit(const Frame& input, const Parameters& params) {
    impl_->submit(input, params);
}

Frame CudaReplay::finish() {
    return impl_->finish();
}

void CudaReplay::select_input_slot(std::size_t slot) {
    impl_->select_input_slot(slot);
}

const ReplayStats& CudaReplay::stats() const noexcept {
    return impl_->accounting.stats;
}

} // namespace graph_fuser
