#include "graph_golden/runner.hpp"

#include <cmath>
#include <functional>
#include <initializer_list>
#include <stdexcept>

namespace graph_golden {
namespace {

std::size_t arity(Op op) {
    switch (op) {
    case Op::constant: return 0;
    case Op::relu: return 1;
    case Op::add: case Op::sub: case Op::mul: case Op::add_relu: return 2;
    case Op::mul_add: case Op::mul_add_relu: return 3;
    }
    throw std::invalid_argument("unknown operator");
}

void fuse(Node& node, Id inputs, const std::vector<Node>& nodes, std::vector<Id>& uses) {
    const auto available = [&](Id id) { return id >= inputs && uses[id - inputs] == 1; };
    if (node.op == Op::add) {
        for (Id side : {0u, 1u}) {
            const Id id = node.args[side];
            if (!available(id)) continue;
            const Node& product = nodes[id - inputs];
            if (product.op == Op::mul) {
                node = {Op::mul_add, {product.args[0], product.args[1], node.args[1 - side]}};
                uses[id - inputs] = 0;
                return;
            }
        }
    } else if (node.op == Op::relu && available(node.args[0])) {
        const Id index = node.args[0] - inputs;
        const Node& sum = nodes[index];
        if (sum.op == Op::add || sum.op == Op::mul_add) {
            node = {sum.op == Op::add ? Op::add_relu : Op::mul_add_relu, sum.args};
            uses[index] = 0;
        }
    }
}

} // namespace

Program::Program(const Graph& graph, Fusion fusion) : input_count_(graph.input_count) {
    if (graph.outputs.empty()) throw std::invalid_argument("no graph outputs");
    if (fusion != Fusion::none && fusion != Fusion::enabled)
        throw std::invalid_argument("unknown fusion mode");
    if (graph.nodes.size() > npos - input_count_) throw std::length_error("ID overflow");

    auto nodes = graph.nodes;
    std::vector<Id> uses(nodes.size());
    for (Id id : graph.outputs) {
        if (id >= input_count_ + nodes.size()) throw std::invalid_argument("invalid output ID");
        if (id >= input_count_) ++uses[id - input_count_];
    }
    // Validate dead nodes too, but only count edges reachable from an output.
    for (Id i = nodes.size(); i-- > 0;) {
        for (Id arg : std::span{nodes[i].args}.first(arity(nodes[i].op))) {
            if (arg >= input_count_ + i) throw std::invalid_argument("invalid operand ID");
            if (uses[i] && arg >= input_count_) ++uses[arg - input_count_];
        }
    }
    if (fusion == Fusion::enabled) {
        for (Id i = 0; i < nodes.size(); ++i)
            if (uses[i]) fuse(nodes[i], input_count_, nodes, uses);
    }

    std::vector<Id> location(nodes.size()), free_slots;
    const auto resolve = [&](Id id) {
        return id < input_count_ ? id : input_count_ + location[id - input_count_];
    };
    for (Id i = 0; i < nodes.size(); ++i) {
        if (!uses[i]) continue;
        Node node = nodes[i];
        for (Id& arg : std::span{node.args}.first(arity(node.op))) {
            const Id id = arg;
            arg = resolve(id);
            // An elementwise instruction can overwrite its last-use operands.
            if (id >= input_count_ && --uses[id - input_count_] == 0)
                free_slots.push_back(location[id - input_count_]);
        }
        if (free_slots.empty()) {
            location[i] = slots_++;
        } else {
            location[i] = free_slots.back();
            free_slots.pop_back();
        }
        steps_.push_back({node, location[i]});
    }
    for (Id id : graph.outputs) outputs_.push_back(resolve(id));
}

namespace {

constexpr Id max_floats = npos / sizeof(float);

std::span<const float> tensor(Id id, Id width, std::span<const float> inputs,
                              std::span<const float> workspace) {
    const Id count = inputs.size() / width;
    if (id < count) return inputs.subspan(id * width, width);
    return workspace.subspan((id - count) * width, width);
}

bool overlaps(std::span<const float> a, std::span<const float> b) {
    if (a.empty() || b.empty()) return false;
    const std::less<const float*> before;
    return before(a.data(), b.data() + b.size()) && before(b.data(), a.data() + a.size());
}

float relu(float x) noexcept { return x <= 0 ? 0.0f : x; }

} // namespace

std::span<const float> Outputs::operator[](Id index) const {
    if (index >= size()) throw std::out_of_range("invalid output index");
    return tensor(ids_[index], width_, inputs_, workspace_);
}

Id Program::workspace_size(Id width) const {
    if (!width || outputs_.empty()) throw std::invalid_argument("empty evaluation");
    if (input_count_ > max_floats / width || slots_ > max_floats / width)
        throw std::length_error("tensor size overflow");
    return slots_ * width;
}

Outputs Program::evaluate(Id width, std::span<const float> inputs,
                          std::span<float> workspace) const & {
    const Id needed = workspace_size(width);
    if (inputs.size() != input_count_ * width || workspace.size() < needed)
        throw std::invalid_argument("incorrect input or workspace size");
    workspace = workspace.first(needed);
    if (overlaps(inputs, workspace)) throw std::invalid_argument("workspace overlaps inputs");

    for (const auto& [node, slot] : steps_) {
        float* dst = workspace.data() + slot * width;
        std::array<const float*, 3> src{};
        for (Id j = 0; j < arity(node.op); ++j)
            src[j] = tensor(node.args[j], width, inputs, workspace).data();
        const auto [a, b, c] = src;
        switch (node.op) {
        case Op::constant:
            for (Id i = 0; i < width; ++i) dst[i] = node.value;
            break;
        case Op::add:
            for (Id i = 0; i < width; ++i) dst[i] = a[i] + b[i];
            break;
        case Op::sub:
            for (Id i = 0; i < width; ++i) dst[i] = a[i] - b[i];
            break;
        case Op::mul:
            for (Id i = 0; i < width; ++i) dst[i] = a[i] * b[i];
            break;
        case Op::relu:
            for (Id i = 0; i < width; ++i) dst[i] = relu(a[i]);
            break;
        case Op::mul_add:
            for (Id i = 0; i < width; ++i) dst[i] = std::fma(a[i], b[i], c[i]);
            break;
        case Op::add_relu:
            for (Id i = 0; i < width; ++i) dst[i] = relu(a[i] + b[i]);
            break;
        case Op::mul_add_relu:
            for (Id i = 0; i < width; ++i) dst[i] = relu(std::fma(a[i], b[i], c[i]));
            break;
        }
    }
    return {outputs_, width, inputs, workspace};
}

Id workspace_size(const Program& reference, const Program& candidate, Id width) {
    if (reference.input_count() != candidate.input_count() ||
        reference.output_count() != candidate.output_count())
        throw std::invalid_argument("incompatible graph interfaces");
    const Id a = reference.workspace_size(width), b = candidate.workspace_size(width);
    if (b > max_floats - a) throw std::length_error("combined workspace overflow");
    return a + b;
}

bool check(const Program& reference, const Program& candidate, Id width,
           std::span<const float> inputs, std::span<float> workspace,
           std::span<Report> reports, Tolerance limits) {
    const Id required = workspace_size(reference, candidate, width);
    if (workspace.size() < required || reports.size() != reference.output_count())
        throw std::invalid_argument("incorrect workspace or report count");
    const Id split = reference.workspace_size(width);
    const auto a = reference.evaluate(width, inputs, workspace.first(split));
    const auto b = candidate.evaluate(width, inputs, workspace.subspan(split, required - split));
    bool passed = true;
    for (Id i = 0; i < reports.size(); ++i) {
        reports[i] = compare(a[i], b[i], limits);
        passed = passed && reports[i].passed;
    }
    return passed;
}

} // namespace graph_golden
