#include "ops.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace accel {
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) throw std::invalid_argument(message);
}

void require_spm(const Memory& memory, uint32_t addr, uint32_t rows, uint32_t row_bytes,
                 uint32_t pitch, const char* operand) {
  if (memory.check_2d(addr, rows, row_bytes, pitch) != Region::kSpm) {
    throw std::invalid_argument(std::string(operand) + " must be in the scratchpad");
  }
}

std::pair<int32_t, int32_t> type_range(DType type) {
  switch (type) {
    case DType::kI8:
      return {-128, 127};
    case DType::kI16:
      return {-32768, 32767};
    case DType::kI32:
      return {std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()};
  }
  return {0, 0};
}

}  // namespace

SimError::SimError(size_t pc_value, const std::string& message)
    : std::runtime_error("pc " + std::to_string(pc_value) + ": " + message),
      pc(pc_value) {}

int32_t load_element(const uint8_t* address, DType type) {
  switch (type) {
    case DType::kI8:
      return static_cast<int8_t>(address[0]);
    case DType::kI16: {
      const auto raw = static_cast<uint16_t>(address[0] | (address[1] << 8));
      return static_cast<int16_t>(raw);
    }
    case DType::kI32: {
      uint32_t raw = 0;
      for (int i = 3; i >= 0; --i) raw = (raw << 8) | address[i];
      return static_cast<int32_t>(raw);
    }
  }
  return 0;
}

void store_element(uint8_t* address, DType type, int32_t value) {
  const auto raw = static_cast<uint32_t>(value);
  for (size_t i = 0; i < dtype_size(type); ++i) {
    address[i] = static_cast<uint8_t>(raw >> (8 * i));
  }
}

int32_t requantize(int32_t value, int32_t scale, uint32_t shift, bool relu, DType out) {
  int64_t product = static_cast<int64_t>(value) * scale;
  if (shift > 0) {
    // Arithmetic shift floors, so adding half first rounds half up.
    product = (product + (int64_t{1} << (shift - 1))) >> shift;
  }
  if (relu) product = std::max<int64_t>(product, 0);
  const auto [low, high] = type_range(out);
  return static_cast<int32_t>(std::clamp<int64_t>(product, low, high));
}

void validate(const Instr& instr, const Memory& memory) {
  switch (instr.op) {
    case Opcode::kHalt:
    case Opcode::kSync:
      return;
    case Opcode::kLoad:
    case Opcode::kStore:
    case Opcode::kDma: {
      require(instr.rows > 0 && instr.cols > 0, "copy needs rows > 0 and cols > 0");
      const Region dst =
          memory.check_2d(instr.dst, instr.rows, instr.cols, instr.dst_pitch());
      const Region src =
          memory.check_2d(instr.src0, instr.rows, instr.cols, instr.src0_pitch());
      if (instr.op == Opcode::kLoad) {
        require(dst == Region::kSpm && src == Region::kDram,
                "load copies DRAM into the scratchpad");
      } else if (instr.op == Opcode::kStore) {
        require(dst == Region::kDram && src == Region::kSpm,
                "store copies the scratchpad into DRAM");
      }
      return;
    }
    case Opcode::kMatmul: {
      require(instr.rows > 0, "matmul needs m > 0");
      require(instr.k >= 1 && instr.k <= kArrayDim, "matmul k must be 1..8");
      require(instr.n >= 1 && instr.n <= kArrayDim, "matmul n must be 1..8");
      require(instr.in_type != DType::kI32, "matmul operands are i8 or i16");
      const bool requant = instr.has(flag::kRequant);
      require(!(requant && instr.has(flag::kAccumulate)),
              "matmul cannot accumulate into a requantized output");
      require(!requant || instr.out_type != DType::kI32,
              "requantized matmul output is i8 or i16");
      const auto in_size = static_cast<uint32_t>(dtype_size(instr.in_type));
      const auto out_size =
          static_cast<uint32_t>(dtype_size(requant ? instr.out_type : DType::kI32));
      require_spm(memory, instr.src0, instr.rows, instr.k * in_size, instr.src0_pitch(),
                  "matmul input");
      require_spm(memory, instr.src1, instr.k, kArrayDim * in_size, instr.src1_pitch(),
                  "matmul weights");
      require_spm(memory, instr.dst, instr.rows, instr.n * out_size, instr.dst_pitch(),
                  "matmul output");
      if (instr.has(flag::kBias)) {
        require_spm(memory, instr.bias, 1, instr.n * 4, instr.n * 4, "matmul bias");
      }
      return;
    }
    case Opcode::kAdd:
    case Opcode::kRelu:
    case Opcode::kRequant: {
      require(instr.rows > 0 && instr.cols > 0, "vector op needs rows > 0 and cols > 0");
      const bool requant = instr.op == Opcode::kRequant;
      require(!requant || instr.out_type != DType::kI32, "requant output is i8 or i16");
      const auto out_size =
          static_cast<uint32_t>(dtype_size(requant ? instr.out_type : DType::kI32));
      require_spm(memory, instr.src0, instr.rows, instr.cols * 4, instr.src0_pitch(),
                  "vector input");
      require_spm(memory, instr.dst, instr.rows, instr.cols * out_size, instr.dst_pitch(),
                  "vector output");
      if (instr.op == Opcode::kAdd) {
        const uint32_t rows = instr.has(flag::kBroadcast) ? 1 : instr.rows;
        require_spm(memory, instr.src1, rows, instr.cols * 4, instr.src1_pitch(),
                    "vector second input");
      }
      return;
    }
  }
  throw std::invalid_argument("unknown opcode");
}

void execute_copy(const Instr& instr, Memory& memory) {
  // Stage through a buffer so overlapping source and destination behave like a
  // DMA that reads everything before it writes.
  std::vector<uint8_t> staging(static_cast<size_t>(instr.rows) * instr.cols);
  for (uint32_t row = 0; row < instr.rows; ++row) {
    auto src = memory.bytes(instr.src0 + row * instr.src0_pitch(), instr.cols);
    std::copy(src.begin(), src.end(), staging.begin() + row * instr.cols);
  }
  for (uint32_t row = 0; row < instr.rows; ++row) {
    auto dst = memory.bytes(instr.dst + row * instr.dst_pitch(), instr.cols);
    std::copy_n(staging.begin() + row * instr.cols, instr.cols, dst.begin());
  }
}

int32_t matmul_epilogue(const Instr& instr, const Memory& memory, uint32_t column,
                        int32_t accumulator) {
  int64_t value = accumulator;
  if (instr.has(flag::kBias)) {
    value += load_element(memory.bytes(instr.bias + column * 4, 4).data(), DType::kI32);
  }
  auto result = static_cast<int32_t>(value);  // int32 wraps like the hardware adder
  if (instr.has(flag::kRequant)) {
    return requantize(result, instr.scale, instr.shift, instr.has(flag::kRelu),
                      instr.out_type);
  }
  if (instr.has(flag::kRelu)) result = std::max(result, 0);
  return result;
}

void execute_matmul(const Instr& instr, Memory& memory) {
  const size_t in_size = dtype_size(instr.in_type);
  const DType out_type = instr.has(flag::kRequant) ? instr.out_type : DType::kI32;
  const size_t out_size = dtype_size(out_type);
  std::vector<int32_t> weights(kArrayDim * kArrayDim);
  for (uint32_t kk = 0; kk < instr.k; ++kk) {
    for (uint32_t j = 0; j < instr.n; ++j) {
      const uint32_t addr = instr.src1 + kk * instr.src1_pitch() +
                            j * static_cast<uint32_t>(in_size);
      weights[kk * kArrayDim + j] =
          load_element(memory.bytes(addr, in_size).data(), instr.in_type);
    }
  }
  for (uint32_t m = 0; m < instr.rows; ++m) {
    const auto a_row = memory.bytes(instr.src0 + m * instr.src0_pitch(), instr.k * in_size);
    auto c_row = memory.bytes(instr.dst + m * instr.dst_pitch(), instr.n * out_size);
    for (uint32_t j = 0; j < instr.n; ++j) {
      // 64-bit sum, then wrap to the 32-bit accumulator the hardware has.
      int64_t sum = 0;
      for (uint32_t kk = 0; kk < instr.k; ++kk) {
        sum += static_cast<int64_t>(load_element(a_row.data() + kk * in_size,
                                                 instr.in_type)) *
               weights[kk * kArrayDim + j];
      }
      auto acc = static_cast<int32_t>(static_cast<uint32_t>(sum));
      if (instr.has(flag::kAccumulate)) {
        acc = static_cast<int32_t>(static_cast<uint32_t>(acc) +
                                   static_cast<uint32_t>(load_element(
                                       c_row.data() + j * 4, DType::kI32)));
      }
      store_element(c_row.data() + j * out_size, out_type,
                    matmul_epilogue(instr, memory, j, acc));
    }
  }
}

void execute_vector(const Instr& instr, Memory& memory) {
  const DType out_type = instr.op == Opcode::kRequant ? instr.out_type : DType::kI32;
  const size_t out_size = dtype_size(out_type);
  for (uint32_t row = 0; row < instr.rows; ++row) {
    const auto src0 = memory.bytes(instr.src0 + row * instr.src0_pitch(), instr.cols * 4);
    std::vector<int32_t> result(instr.cols);
    for (uint32_t col = 0; col < instr.cols; ++col) {
      const int32_t a = load_element(src0.data() + col * 4, DType::kI32);
      switch (instr.op) {
        case Opcode::kAdd: {
          const uint32_t b_row = instr.has(flag::kBroadcast) ? 0 : row;
          const uint32_t addr = instr.src1 + b_row * instr.src1_pitch() + col * 4;
          const int32_t b = load_element(memory.bytes(addr, 4).data(), DType::kI32);
          result[col] = static_cast<int32_t>(static_cast<uint32_t>(a) +
                                             static_cast<uint32_t>(b));
          break;
        }
        case Opcode::kRelu:
          result[col] = std::max(a, 0);
          break;
        case Opcode::kRequant:
          result[col] = requantize(a, instr.scale, instr.shift, instr.has(flag::kRelu),
                                   instr.out_type);
          break;
        default:
          throw std::invalid_argument("not a vector instruction");
      }
    }
    auto dst = memory.bytes(instr.dst + row * instr.dst_pitch(), instr.cols * out_size);
    for (uint32_t col = 0; col < instr.cols; ++col) {
      store_element(dst.data() + col * out_size, out_type, result[col]);
    }
  }
}

uint64_t useful_macs(const Instr& instr) {
  if (instr.op != Opcode::kMatmul) return 0;
  return static_cast<uint64_t>(instr.rows) * instr.k * instr.n;
}

}  // namespace accel
