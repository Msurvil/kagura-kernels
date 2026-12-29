// SPDX-License-Identifier: MIT
#pragma once

#include <string_view>

namespace examples {

inline constexpr std::string_view arithmetic = R"gbnf(
root   ::= ws expr
expr   ::= term ([+-] ws term)*
term   ::= factor ([*/] ws factor)*
factor ::= ("-" ws)? (number ws | "(" ws expr ")" ws)
number ::= [0-9]+ ("." [0-9]+)?
ws     ::= [ \t]*
)gbnf";

inline constexpr std::string_view csv = R"gbnf(
root   ::= row (eol row)*
row    ::= field ("," field)*
field  ::= [^",\r\n]* | "\"" ([^"] | "\"\"")* "\""
eol    ::= "\r"? "\n"
)gbnf";

inline constexpr std::string_view json = R"gbnf(
# Require a document container at the top level.
root   ::= ws (object | array) ws
object ::= "{" ws (pair ("," ws pair)*)? "}"
pair   ::= string ws ":" ws value ws
array  ::= "[" ws (value ws ("," ws value ws)*)? "]"
value  ::= object | array | string | number
         | "true" | "false" | "null"
string ::= "\"" ([^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" hex hex hex hex))* "\""
hex    ::= [a-fA-F0-9]
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?
ws     ::= [ \t\r\n]*
)gbnf";

inline constexpr std::string_view ini = R"gbnf(
root    ::= section? entry (nl section? entry)* nl?
section ::= "[" key "]" nl
entry   ::= key h "=" h (quoted | [a-zA-Z0-9_./-]+) h
key     ::= [a-zA-Z_] [a-zA-Z0-9_.-]*
quoted  ::= "\"" ([^"\\\r\n] | "\\" ["\\])* "\""
h       ::= [ \t]*
nl      ::= "\r"? "\n"
)gbnf";

inline constexpr std::string_view sql = R"gbnf(
root   ::= "SELECT" gap ("*" | id (ws "," ws id)*) gap "FROM" gap id
           (gap "WHERE" gap test (gap "AND" gap test)*)? ws ";"? ws
test   ::= id ws ("=" | "<>" | "<" | ">") ws ([0-9]+ | string)
id     ::= [A-Za-z_] [A-Za-z0-9_]*
string ::= "'" ([^'\n] | "''")* "'"
gap    ::= [ \t\n]+
ws     ::= [ \t\n]*
)gbnf";

} // namespace examples
