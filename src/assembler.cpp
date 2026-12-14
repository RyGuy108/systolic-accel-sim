#include "assembler.hpp"

#include <array>
#include <cctype>
#include <charconv>
#include <map>
#include <sstream>

namespace accel {
namespace {

std::string strip_comment(std::string_view line) {
  const auto cut = line.find_first_of("#;");
  return std::string(line.substr(0, cut));
}

std::vector<std::string> split_words(const std::string& text) {
  std::istringstream stream(text);
  std::vector<std::string> words;
  for (std::string word; stream >> word;) words.push_back(word);
  return words;
}

class Parser {
 public:
  int64_t value(std::string_view text, size_t line) const {
    int64_t total = 0;
    size_t start = 0;
    while (start <= text.size()) {
      const auto plus = text.find('+', start);
      const auto term = text.substr(start, plus == std::string_view::npos
                                               ? std::string_view::npos
                                               : plus - start);
      total += term_value(term, line);
      if (plus == std::string_view::npos) break;
      start = plus + 1;
    }
    return total;
  }

  void define(const std::string& name, int64_t number) { symbols_[name] = number; }

 private:
  int64_t term_value(std::string_view term, size_t line) const {
    if (term.empty()) throw AsmError(line, "empty value");
    const bool negative = term.front() == '-';
    std::string_view digits = negative ? term.substr(1) : term;
    int base = 10;
    if (digits.size() > 2 && digits[0] == '0' && (digits[1] == 'x' || digits[1] == 'X')) {
      base = 16;
      digits = digits.substr(2);
    }
    if (!digits.empty() && std::isdigit(static_cast<unsigned char>(term[negative])) != 0) {
      uint64_t parsed = 0;
      const auto [end, error] =
          std::from_chars(digits.data(), digits.data() + digits.size(), parsed, base);
      if (error != std::errc() || end != digits.data() + digits.size()) {
        throw AsmError(line, "bad number '" + std::string(term) + "'");
      }
      return negative ? -static_cast<int64_t>(parsed) : static_cast<int64_t>(parsed);
    }
    const auto found = symbols_.find(std::string(term));
    if (found == symbols_.end()) {
      throw AsmError(line, "unknown symbol '" + std::string(term) + "'");
    }
    return found->second;
  }

  std::map<std::string, int64_t> symbols_;
};

uint32_t as_u32(int64_t value, size_t line, const std::string& key) {
  if (value < 0 || value > UINT32_MAX) {
    throw AsmError(line, key + " is out of range");
  }
  return static_cast<uint32_t>(value);
}

}  // namespace

AsmError::AsmError(size_t line_number, const std::string& message)
    : std::runtime_error("line " + std::to_string(line_number) + ": " + message),
      line(line_number) {}

std::vector<Instr> assemble(std::string_view source) {
  Parser parser;
  std::vector<Instr> program;
  std::istringstream stream{std::string(source)};
  size_t line_number = 0;
  for (std::string raw; std::getline(stream, raw);) {
    ++line_number;
    const auto words = split_words(strip_comment(raw));
    if (words.empty()) continue;

    if (words[0] == ".equ") {
      if (words.size() != 3) throw AsmError(line_number, ".equ takes a name and a value");
      parser.define(words[1], parser.value(words[2], line_number));
      continue;
    }

    const auto op = opcode_from_name(words[0]);
    if (!op) throw AsmError(line_number, "unknown instruction '" + words[0] + "'");
    Instr instr;
    instr.op = *op;
    for (size_t i = 1; i < words.size(); ++i) {
      const std::string& word = words[i];
      const auto equals = word.find('=');
      if (equals == std::string::npos) {
        if (word == "acc") {
          instr.flags |= flag::kAccumulate;
        } else if (word == "bcast") {
          instr.flags |= flag::kBroadcast;
        } else if (word == "relu") {
          instr.flags |= flag::kRelu;
        } else {
          throw AsmError(line_number, "unknown flag '" + word + "'");
        }
        continue;
      }
      const std::string key = word.substr(0, equals);
      const std::string text = word.substr(equals + 1);
      if (key == "type" || key == "out") {
        const auto type = dtype_from_name(text);
        if (!type) throw AsmError(line_number, "unknown type '" + text + "'");
        if (key == "type") {
          instr.in_type = *type;
        } else {
          instr.out_type = *type;
          if (instr.op == Opcode::kMatmul) instr.flags |= flag::kRequant;
        }
        continue;
      }
      const int64_t number = parser.value(text, line_number);
      if (key == "scale") {
        if (number < -32768 || number > 32767) {
          throw AsmError(line_number, "scale is out of range");
        }
        instr.scale = static_cast<int32_t>(number);
        continue;
      }
      const uint32_t value = as_u32(number, line_number, key);
      if (key == "dst") {
        instr.dst = value;
      } else if (key == "src0") {
        instr.src0 = value;
      } else if (key == "src1") {
        instr.src1 = value;
      } else if (key == "rows" || key == "m") {
        instr.rows = value;
      } else if (key == "cols") {
        instr.cols = value;
      } else if (key == "k") {
        instr.k = value;
      } else if (key == "n") {
        instr.n = value;
      } else if (key == "dst_stride") {
        instr.dst_stride = value;
      } else if (key == "src0_stride") {
        instr.src0_stride = value;
      } else if (key == "src1_stride") {
        instr.src1_stride = value;
      } else if (key == "bias") {
        instr.bias = value;
        instr.flags |= flag::kBias;
      } else if (key == "shift") {
        instr.shift = value;
      } else {
        throw AsmError(line_number, "unknown field '" + key + "'");
      }
    }
    try {
      std::array<uint8_t, kInstrBytes> scratch{};
      encode(instr, scratch);  // reject fields that do not fit their encoding
    } catch (const EncodeError& error) {
      throw AsmError(line_number, error.what());
    }
    program.push_back(instr);
  }
  return program;
}

}  // namespace accel
