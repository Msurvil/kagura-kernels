#include <data_code_fim_generator/fim.hpp>

#include <charconv>
#include <ostream>

namespace data_code_fim {
namespace {

// Unformatted writes keep locale, width, base and fill settings out of the record.
void bytes(std::ostream& out, std::string_view text) {
  if (!text.empty()) out.write(text.data(), static_cast<std::streamsize>(text.size()));
}

void number(std::ostream& out, std::uint64_t value) {
  char buffer[20];
  const auto result = std::to_chars(buffer, buffer + sizeof buffer, value);
  out.write(buffer, result.ptr - buffer);
}

void json_string(std::ostream& out, std::string_view text) {
  out.put('"');
  std::size_t from = 0;
  for (std::size_t i = 0; i < text.size(); ++i) {
    const auto c = static_cast<unsigned char>(text[i]);
    if (c >= 0x20 && c != '"' && c != '\\') continue;
    bytes(out, text.substr(from, i - from));
    switch (c) {
      case '"':  bytes(out, "\\\""); break;
      case '\\': bytes(out, "\\\\"); break;
      case '\b': bytes(out, "\\b"); break;
      case '\f': bytes(out, "\\f"); break;
      case '\n': bytes(out, "\\n"); break;
      case '\r': bytes(out, "\\r"); break;
      case '\t': bytes(out, "\\t"); break;
      default:
        constexpr char hex[] = "0123456789abcdef";
        bytes(out, "\\u00");
        out.put(hex[c >> 4U]).put(hex[c & 0x0fU]);
    }
    from = i + 1;
  }
  bytes(out, text.substr(from));
  out.put('"');
}

}  // namespace

void write_jsonl(std::ostream& out, const FimSampleView& sample) {
  bytes(out, "{\"path\":");
  json_string(out, sample.path);
  bytes(out, ",\"language\":");
  json_string(out, language_name(sample.language));
  bytes(out, ",\"format\":");
  json_string(out, format_name(sample.format));
  bytes(out, ",\"span_type\":");
  json_string(out, span_type_name(sample.span_type));
  bytes(out, ",\"sample_id\":");
  number(out, sample.sample_id);
  bytes(out, ",\"middle_begin\":");
  number(out, sample.middle_begin);
  bytes(out, ",\"middle_end\":");
  number(out, sample.middle_end);
  bytes(out, ",\"context\":");
  json_string(out, sample.context);
  bytes(out, ",\"prefix\":");
  json_string(out, sample.prefix);
  bytes(out, ",\"middle\":");
  json_string(out, sample.middle);
  bytes(out, ",\"suffix\":");
  json_string(out, sample.suffix);
  bytes(out, "}\n");
}

void write_raw(std::ostream& out, const FimSampleView& sample) {
  auto prefix = [&] {
    bytes(out, "<fim_prefix>");
    bytes(out, sample.context);
    bytes(out, sample.prefix);
  };
  auto suffix = [&] {
    bytes(out, "<fim_suffix>");
    bytes(out, sample.suffix);
  };
  if (sample.format == FimFormat::PSM) {
    prefix();
    suffix();
  } else {
    suffix();
    prefix();
  }
  bytes(out, "<fim_middle>");
  bytes(out, sample.middle);
  bytes(out, "<fim_end>\n");
}

void GenerationStats::write_json(std::ostream& out) const {
  bytes(out, "{\"samples\":");
  number(out, samples);
  bytes(out, ",\"psm\":");
  number(out, psm_samples);
  bytes(out, ",\"spm\":");
  number(out, spm_samples);
  bytes(out, ",\"source_bytes\":");
  number(out, source_bytes);
  bytes(out, ",\"context_bytes\":");
  number(out, context_bytes);
  bytes(out, ",\"span_types\":{");
  for (std::size_t i = 0; i < by_span.size(); ++i) {
    if (i != 0) out.put(',');
    json_string(out, span_type_name(static_cast<SpanType>(i)));
    bytes(out, ":{\"samples\":");
    number(out, by_span[i].samples);
    bytes(out, ",\"middle_bytes\":");
    number(out, by_span[i].middle_bytes);
    bytes(out, ",\"min_bytes\":");
    number(out, by_span[i].min_bytes);
    bytes(out, ",\"max_bytes\":");
    number(out, by_span[i].max_bytes);
    out.put('}');
  }
  bytes(out, "}}");
}

}  // namespace data_code_fim
