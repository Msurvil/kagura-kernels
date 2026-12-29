#pragma once

#include "tdml/ledger.hpp"

#include <string>
#include <string_view>

namespace tdml {

// Decoding accepts only the canonical representation and checks every snapshot.
[[nodiscard]] std::string to_json(const ManifestLedger& ledger);
[[nodiscard]] ManifestLedger from_json(std::string_view json);
[[nodiscard]] std::string to_ndjson(const ManifestLedger& ledger);
[[nodiscard]] ManifestLedger from_ndjson(std::string_view ndjson);

[[nodiscard]] std::string shard_to_json(const Shard& shard);
[[nodiscard]] Shard shard_from_json(std::string_view json);

} // namespace tdml
