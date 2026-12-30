#include <graph_alias/verifier.hpp>

#include <algorithm>
#include <utility>

namespace graph_alias {

std::string_view describe(Reason reason) noexcept {
    switch (reason) {
    case Reason::safe: return "safe to reuse";
    case Reason::invalid_op: return "operation out of range";
    case Reason::invalid_slot: return "access slot out of range";
    case Reason::undeclared: return "kernel does not authorize this pair";
    case Reason::same_storage: return "input and output already share storage";
    case Reason::protected_input: return "input storage cannot be donated";
    case Reason::fixed_output: return "output storage cannot be relocated";
    case Reason::empty: return "empty mapping";
    case Reason::size_mismatch: return "byte counts differ";
    case Reason::partial_output: return "output must cover its entire buffer";
    case Reason::misaligned: return "input cannot guarantee output alignment";
    case Reason::earlier_output_use: return "output storage is already in use";
    case Reason::conflicting_operand: return "another operand overlaps the mapping";
    case Reason::lost_input: return "read of overwritten input";
    case Reason::lost_output: return "read of overwritten output";
    case Reason::simultaneous_access: return "another op would gain a write alias";
    }
    return "unknown decision";
}

Verifier::Verifier(Graph graph)
    : graph_(std::move(graph)), histories_(graph_.buffers_.size()) {
    auto record = [this](std::size_t step, Access access) {
        const Region r = graph_.region(access.view);
        if (r.bytes != 0) {
            histories_[r.storage].push_back(
                {step, r.offset, r.offset + r.bytes, access.view, access.mode});
        }
    };
    for (std::size_t i = 0; i < graph_.op_count(); ++i) {
        for (Access access : graph_.ops_[i].accesses) {
            record(i, access);
        }
    }
    for (View view : graph_.observed_) {
        record(graph_.op_count(), {view, Mode::read});
    }
}

Verdict Verifier::check(Op op, Reuse pair) const noexcept {
    if (op.index >= graph_.op_count()) {
        return {Reason::invalid_op};
    }
    const auto& [args, allowed] = graph_.ops_[op.index];
    if (pair.input >= args.size() || pair.output >= args.size()) {
        return {Reason::invalid_slot};
    }
    if (std::find(allowed.begin(), allowed.end(), pair) == allowed.end()) {
        return {Reason::undeclared};
    }

    const View source = args[pair.input].view;
    const View dest = args[pair.output].view;
    const Region input = graph_.region(source);
    const Region output = graph_.region(dest);
    const auto& from = graph_.buffers_[input.storage];
    const auto& to = graph_.buffers_[output.storage];
    if (input.storage == output.storage) {
        return {Reason::same_storage};
    }
    if (from.kind != Storage::temporary) {
        return {Reason::protected_input};
    }
    if (to.kind != Storage::temporary) {
        return {Reason::fixed_output};
    }
    if (input.bytes != output.bytes) {
        return {Reason::size_mismatch};
    }
    if (input.bytes == 0) {
        return {Reason::empty};
    }
    if (output.bytes != to.bytes) {
        return {Reason::partial_output};
    }
    if (from.alignment < to.alignment || input.offset % to.alignment != 0) {
        return {Reason::misaligned};
    }

    // The nonempty write itself guarantees at least one event.
    const auto first = histories_[output.storage].front().step;
    if (first < op.index) {
        return {Reason::earlier_output_use, Op{first}};
    }
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i != pair.input && i != pair.output &&
            (graph_.overlaps(args[i].view, source) || graph_.overlaps(args[i].view, dest))) {
            return {Reason::conflicting_operand, op};
        }
    }
    return check_lifetime(op, input, output);
}

Verdict Verifier::check_lifetime(Op op, Region input, Region output) const noexcept {
    auto future = [this, op](Region r) {
        const auto& history = histories_[r.storage];
        const auto first = std::ranges::upper_bound(history, op.index, {}, &Event::step);
        return std::span<const Event>(first, history.end());
    };
    const auto input_events = future(input);
    const auto output_events = future(output);

    struct Effects {
        bool read = false;
        bool write = false;
    };
    // Group an op's effects before changing ownership. Shrink the run whenever
    // an event would start or stop covering the byte being checked.
    auto consume = [](std::span<const Event>& events, std::size_t step,
                      std::uint64_t at, std::uint64_t& run) {
        Effects effects;
        while (!events.empty() && events.front().step == step) {
            const Event& e = events.front();
            events = events.subspan(1);
            if (at < e.begin) {
                run = (std::min)(run, e.begin - at);
            } else if (at < e.end) {
                run = (std::min)(run, e.end - at);
                effects.read |= e.mode != Mode::write;
                effects.write |= e.mode != Mode::read;
            }
        }
        return effects;
    };
    auto next_step = [](std::span<const Event> events) {
        return events.empty() ? Op{}.index : events.front().step;
    };

    for (std::uint64_t byte = 0; byte < input.bytes;) {
        auto left = input_events;
        auto right = output_events;
        std::uint64_t run = input.bytes - byte;
        bool output_owns = true;
        // If the non-owner has no future accesses, sharing cannot be observed.
        while (output_owns ? !left.empty() : !right.empty()) {
            const auto step = (std::min)(next_step(left), next_step(right));
            const Effects x = consume(left, step, input.offset + byte, run);
            const Effects y = consume(right, step, byte, run);
            if ((x.write && (y.write || y.read)) || (y.write && x.read)) {
                return {Reason::simultaneous_access, Op{step}, byte};
            }
            if (output_owns && x.read) {
                return {Reason::lost_input, Op{step}, byte};
            }
            if (!output_owns && y.read) {
                return {Reason::lost_output, Op{step}, byte};
            }
            if (x.write || y.write) {
                output_owns = y.write;
            }
        }
        byte += run;
    }
    return {Reason::safe};
}

} // namespace graph_alias
