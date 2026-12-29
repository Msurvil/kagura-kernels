#include "test.hpp"

namespace test {

void cases() {
    using gsv::Code;
    fixture::TempDir dir;
    const auto first = dir.path / "a", second = dir.path / "b";
    fixture::make_set(first, 3);
    fixture::make_set(second, 2, true);
    const auto left = gsv::inspect(first);
    auto right = gsv::inspect(second);
    gsv::check_topology(left, right);
    gsv::check_topology(right, left);
    CHECK(left.shards[0].tensors[0].type != right.shards[0].tensors[0].type);
    const auto compare = [&] { gsv::check_topology(left, right); };
    right.shards[1].tensors[0].dimensions[1]++;
    test::rejects(Code::topology, compare);
    right = gsv::inspect(second);
    right.shards[0].tensors[1].name += "x";
    test::rejects(Code::topology, compare);
    right = gsv::inspect(second);
    right.architecture = "different";
    test::rejects(Code::topology, compare);
    right = gsv::inspect(second);
    right.topology["example.expert_count"] = 7;
    test::rejects(Code::topology, compare);
    right = gsv::inspect(second);
    right.shards[1].tensors.pop_back();
    test::rejects(Code::topology, compare);

    const auto file = dir.path / "model.gguf";
    fixture::Header h;
    h.text("general.architecture", "example");
    h.integer("example.expert_count", 2);
    h.integer("example.block_count", 1);
    const auto read = [&] { return gsv::inspect(file); };
    fixture::generate(file, {{"blk.0.expert.0.up", {32}, 1}}, h);
    test::rejects(Code::missing, read);
    fixture::generate(file, {{"blk.0.expert.2.up", {32}, 1}}, h);
    test::rejects(Code::topology, read);
    fixture::generate(file, {{"blk.0.ffn_down.1.weight", {32}, 1}}, h);
    test::rejects(Code::missing, read);
    fixture::generate(file, {{"blk.0.ffn_up.weight", {32}, 1},
                             {"blk.0.ffn_down.1.weight", {32}, 2},
                             {"blk.0.ffn_down.0.weight", {32}, 8}}, h);
    CHECK(read().shards.front().tensors.size() == 3);
    fixture::generate(file, {{"blk.1.weight", {32}, 1}}, h);
    test::rejects(Code::topology, read);
    fixture::generate(file, {{"blk.0.ffn_up_exps.weight", {32, 2, 3}, 2}}, h);
    test::rejects(Code::topology, read);
    fixture::generate(file, {{"blk.0.ffn_up_exps.weight", {32, 2, 2}, 2}}, h);
    CHECK(read().shards.size() == 1);
    h.integer("example.expert_used_count", 3);
    fixture::generate(file, {{"blk.0.weight", {32}, 1}}, h);
    test::rejects(Code::topology, read);
    h = {};
    h.text("general.architecture", "example");
    h.integer("example.block_count", 3);
    fixture::generate(file, {{"blk.0.weight", {1}, 0}, {"blk.2.weight", {1}, 0}}, h);
    test::rejects(Code::missing, read);
}

} // namespace test

int main() { return test::run(test::cases); }
