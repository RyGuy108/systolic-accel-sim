// Text assembly for the ISA. One instruction per line:
//
//   .equ A 0x80000000           # named constant
//   load   dst=A src0=0x0 rows=8 cols=8
//   matmul dst=A+0x100 src0=A src1=A+0x40 m=8 k=8 n=8 type=i8 acc
//   halt
//
// disassemble() in isa.hpp prints the same syntax back.
#pragma once

#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "isa.hpp"

namespace accel {

struct AsmError : std::runtime_error {
  AsmError(size_t line, const std::string& message);
  size_t line;
};

std::vector<Instr> assemble(std::string_view source);

}  // namespace accel
