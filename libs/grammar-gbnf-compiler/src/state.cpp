// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <unordered_set>
#include <utility>

namespace gbnf::detail {
namespace {

using Stack = std::vector<Index>;

struct StackHash {
    std::size_t operator()(const Stack& stack) const noexcept {
        std::size_t h = 0;
        for (auto pc : stack) h = h * 16777619u + pc;
        return h;
    }
};

class Closure {
public:
    Closure(const Program& program, Frontier& out) : program_(program), out_(out) {
        out_.active.clear();
        out_.returns.clear();
        out_.allowed.reset();
        out_.accepting = false;
    }

    void seed(Index pc, std::span<const Index> returns = {}) {
        stack_.assign(returns.begin(), returns.end());
        enqueue(pc);
    }

    void expand() {
        while (!pending_.empty()) {
            stack_ = *pending_.back();
            pending_.pop_back();
            const Index pc = stack_.back();
            stack_.pop_back();
            const auto& inst = program_.code[pc];
            switch (inst.op) {
            case Op::ret:
                if (stack_.empty()) {
                    out_.accepting = true;
                } else {
                    const auto target = stack_.back();
                    stack_.pop_back();
                    enqueue(target);
                }
                break;
            case Op::match:
                out_.active.push_back({pc, checked_index(out_.returns.size()),
                                      checked_index(stack_.size())});
                out_.returns.insert(out_.returns.end(), stack_.begin(), stack_.end());
                out_.allowed |= program_.sets[inst.arg];
                break;
            case Op::call:
                // Returning immediately after this call is a tail call.
                if (inst.next != 0) {
                    if (stack_.size() >= program_.max_depth) break;
                    stack_.push_back(inst.next);
                }
                enqueue(program_.entries[inst.arg]);
                break;
            case Op::split:
                enqueue(inst.arg);
                enqueue(inst.next);
                break;
            }
        }
    }

private:
    // Compare complete stacks. Two calls at the same instruction can have
    // different continuations, and both must be kept in that case.
    void enqueue(Index pc) {
        stack_.push_back(pc);
        const auto [it, inserted] = seen_.insert(stack_);
        if (inserted) pending_.push_back(&*it); // stable across rehashes
        stack_.pop_back();
    }

    const Program& program_;
    Frontier& out_;
    Stack stack_;
    std::unordered_set<Stack, StackHash> seen_;
    std::vector<const Stack*> pending_;
};

} // namespace

void start(const Program& program, Frontier& out) {
    Closure closure(program, out);
    closure.seed(program.root);
    closure.expand();
}

bool step(const Program& program, const Frontier& from, std::uint8_t byte, Frontier& out) {
    if (!from.allowed[byte]) return false;
    Closure closure(program, out);
    const std::span<const Index> returns(from.returns);
    for (const auto& stack : from.active) {
        const auto& inst = program.code[stack.pc];
        if (program.sets[inst.arg][byte]) {
            closure.seed(inst.next, returns.subspan(stack.offset, stack.depth));
        }
    }
    closure.expand();
    return out.accepting || !out.active.empty();
}

} // namespace gbnf::detail

namespace gbnf {

GrammarState Grammar::start() const {
    auto frontier = std::make_shared<detail::Frontier>();
    detail::start(*program_, *frontier);
    if (frontier->active.empty() && !frontier->accepting) {
        throw std::length_error("max_stack_depth excludes all initial stacks");
    }
    return GrammarState(program_, std::move(frontier));
}

GrammarState::GrammarState(std::shared_ptr<const detail::Program> program,
                           std::shared_ptr<const detail::Frontier> frontier)
    : program_(std::move(program)), frontier_(std::move(frontier)) {}

bool GrammarState::advance_byte(std::uint8_t byte) {
    if (!frontier_->allowed[byte]) return false;
    auto next = std::make_shared<detail::Frontier>();
    if (!detail::step(*program_, *frontier_, byte, *next)) return false;
    frontier_ = std::move(next);
    return true;
}

bool GrammarState::advance_token(std::string_view bytes) {
    auto branch = snapshot();
    for (char c : bytes) {
        if (!branch.advance_byte(static_cast<std::uint8_t>(c))) return false;
    }
    *this = std::move(branch);
    return true;
}

bool GrammarState::can_finish() const noexcept { return frontier_->accepting; }

std::size_t GrammarState::stack_count() const noexcept {
    return frontier_->active.size() + static_cast<std::size_t>(frontier_->accepting);
}

} // namespace gbnf
