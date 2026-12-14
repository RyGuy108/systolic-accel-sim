// Instruction set of the accelerator.
//
// Every instruction is 32 bytes (eight little-endian 32-bit words) so the
// fetch unit never has to decode a length. See docs/ISA.md for the full table.
#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace accel {

// Size of the systolic array (kArrayDim x kArrayDim processing elements).
inline constexpr uint32_t kArrayDim = 8;
inline constexpr size_t kInstrBytes = 32;

enum class Opcode : uint8_t {
  kHalt = 0,     // stop after all units are idle
  kLoad = 1,     // blocking 2D copy, DRAM -> scratchpad
  kStore = 2,    // blocking 2D copy, scratchpad -> DRAM
  kDma = 3,      // asynchronous 2D copy between any two regions
  kSync = 4,     // wait until every queued DMA has finished
  kMatmul = 5,   // C[m x n] (=|+=) A[m x k] * W[k x n] on the systolic array
  kAdd = 6,      // int32 elementwise add (optionally broadcasting one row)
  kRelu = 7,     // int32 elementwise max(x, 0)
  kRequant = 8,  // int32 -> int8/int16 with a fixed-point scale and rounding
};
inline constexpr int kNumOpcodes = 9;

enum class DType : uint8_t { kI8 = 0, kI16 = 1, kI32 = 2 };

size_t dtype_size(DType type);
std::string_view dtype_name(DType type);
std::string_view opcode_name(Opcode op);
std::optional<Opcode> opcode_from_name(std::string_view name);
std::optional<DType> dtype_from_name(std::string_view name);

namespace flag {
inline constexpr uint8_t kAccumulate = 1 << 0;  // MATMUL: C += A*W instead of C = A*W
inline constexpr uint8_t kBroadcast = 1 << 1;   // ADD: reuse row 0 of src1 for every row
inline constexpr uint8_t kBias = 1 << 2;        // MATMUL epilogue: add int32 bias[n]
inline constexpr uint8_t kRelu = 1 << 3;        // MATMUL epilogue / REQUANT: clamp at 0
inline constexpr uint8_t kRequant = 1 << 4;     // MATMUL epilogue: requantize to out_type
}  // namespace flag

struct Instr {
  Opcode op = Opcode::kHalt;
  uint8_t flags = 0;
  DType in_type = DType::kI8;    // MATMUL operand type
  DType out_type = DType::kI32;  // REQUANT / fused MATMUL output type

  uint32_t dst = 0;
  uint32_t src0 = 0;
  uint32_t src1 = 0;  // MATMUL: packed weight tile (kArrayDim x kArrayDim)

  // LOAD/STORE/DMA: rows x cols bytes. ADD/RELU/REQUANT: rows x cols elements.
  // MATMUL: rows is M (streamed rows of A); k and n are the active tile size.
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t k = 0;
  uint32_t n = 0;

  // Byte distance between consecutive rows. 0 means "packed" (row size).
  uint32_t dst_stride = 0;
  uint32_t src0_stride = 0;
  uint32_t src1_stride = 0;

  uint32_t bias = 0;   // MATMUL fused bias vector (int32[n])
  int32_t scale = 0;   // REQUANT: y = round(x * scale / 2^shift)
  uint32_t shift = 0;

  bool has(uint8_t flag) const { return (flags & flag) != 0; }
  // Strides with the packed default applied.
  uint32_t dst_pitch() const;
  uint32_t src0_pitch() const;
  uint32_t src1_pitch() const;

  bool operator==(const Instr&) const = default;
};

struct EncodeError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Throws EncodeError when a field does not fit its encoding.
void encode(const Instr& instr, std::span<uint8_t, kInstrBytes> out);
Instr decode(std::span<const uint8_t, kInstrBytes> in);

std::vector<uint8_t> encode_program(const std::vector<Instr>& program);
std::vector<Instr> decode_program(std::span<const uint8_t> bytes);

// One line of assembly that the assembler reads back to the same Instr.
std::string disassemble(const Instr& instr);

}  // namespace accel
