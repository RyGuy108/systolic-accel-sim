// Architectural meaning of each instruction, shared by the functional and the
// cycle-level simulators so both always agree on results.
#pragma once

#include <cstdint>
#include <string>

#include "isa.hpp"
#include "memory.hpp"

namespace accel {

struct SimError : std::runtime_error {
  SimError(size_t pc, const std::string& message);
  size_t pc;
};

// Throws MemoryError or std::invalid_argument when an instruction is malformed
// or touches memory it may not.
void validate(const Instr& instr, const Memory& memory);

int32_t load_element(const uint8_t* address, DType type);
void store_element(uint8_t* address, DType type, int32_t value);

// round(x * scale / 2^shift), rounding half up, saturated to the output type.
int32_t requantize(int32_t value, int32_t scale, uint32_t shift, bool relu, DType out);

// MATMUL epilogue for one output element: bias, ReLU and requantization.
int32_t matmul_epilogue(const Instr& instr, const Memory& memory, uint32_t column,
                        int32_t accumulator);

void execute_copy(const Instr& instr, Memory& memory);
void execute_matmul(const Instr& instr, Memory& memory);
void execute_vector(const Instr& instr, Memory& memory);  // ADD, RELU, REQUANT

// Multiply-accumulates the array does for one MATMUL (padding excluded).
uint64_t useful_macs(const Instr& instr);

}  // namespace accel
