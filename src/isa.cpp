#include "isa.hpp"

#include <array>
#include <cstring>
#include <sstream>

namespace accel {
namespace {

constexpr std::array<std::string_view, kNumOpcodes> kOpcodeNames = {
    "halt", "load", "store", "dma", "sync", "matmul", "add", "relu", "requant"};

uint32_t read_word(std::span<const uint8_t, kInstrBytes> in, size_t index) {
  const size_t base = index * 4;
  return static_cast<uint32_t>(in[base]) | (static_cast<uint32_t>(in[base + 1]) << 8) |
         (static_cast<uint32_t>(in[base + 2]) << 16) |
         (static_cast<uint32_t>(in[base + 3]) << 24);
}

void write_word(std::span<uint8_t, kInstrBytes> out, size_t index, uint32_t value) {
  const size_t base = index * 4;
  for (size_t i = 0; i < 4; ++i) {
    out[base + i] = static_cast<uint8_t>(value >> (8 * i));
  }
}

void require_fits(uint32_t value, int bits, const char* field) {
  if (bits < 32 && value >= (1U << bits)) {
    throw EncodeError(std::string(field) + " does not fit in " + std::to_string(bits) +
                      " bits");
  }
}

std::string hex(uint32_t value) {
  std::ostringstream out;
  out << "0x" << std::hex << value;
  return out.str();
}

}  // namespace

size_t dtype_size(DType type) {
  switch (type) {
    case DType::kI8:
      return 1;
    case DType::kI16:
      return 2;
    case DType::kI32:
      return 4;
  }
  return 0;
}

std::string_view dtype_name(DType type) {
  switch (type) {
    case DType::kI8:
      return "i8";
    case DType::kI16:
      return "i16";
    case DType::kI32:
      return "i32";
  }
  return "?";
}

std::string_view opcode_name(Opcode op) {
  const auto index = static_cast<size_t>(op);
  return index < kOpcodeNames.size() ? kOpcodeNames[index] : "invalid";
}

std::optional<Opcode> opcode_from_name(std::string_view name) {
  for (size_t i = 0; i < kOpcodeNames.size(); ++i) {
    if (kOpcodeNames[i] == name) {
      return static_cast<Opcode>(i);
    }
  }
  return std::nullopt;
}

std::optional<DType> dtype_from_name(std::string_view name) {
  if (name == "i8") return DType::kI8;
  if (name == "i16") return DType::kI16;
  if (name == "i32") return DType::kI32;
  return std::nullopt;
}

uint32_t Instr::dst_pitch() const {
  if (dst_stride != 0) return dst_stride;
  switch (op) {
    case Opcode::kMatmul:
      return n * static_cast<uint32_t>(
                     dtype_size(has(flag::kRequant) ? out_type : DType::kI32));
    case Opcode::kAdd:
    case Opcode::kRelu:
      return cols * 4;
    case Opcode::kRequant:
      return cols * static_cast<uint32_t>(dtype_size(out_type));
    default:
      return cols;
  }
}

uint32_t Instr::src0_pitch() const {
  if (src0_stride != 0) return src0_stride;
  switch (op) {
    case Opcode::kMatmul:
      return k * static_cast<uint32_t>(dtype_size(in_type));
    case Opcode::kAdd:
    case Opcode::kRelu:
    case Opcode::kRequant:
      return cols * 4;
    default:
      return cols;
  }
}

uint32_t Instr::src1_pitch() const {
  if (src1_stride != 0) return src1_stride;
  if (op == Opcode::kMatmul) {
    return kArrayDim * static_cast<uint32_t>(dtype_size(in_type));
  }
  return cols * 4;
}

void encode(const Instr& instr, std::span<uint8_t, kInstrBytes> out) {
  require_fits(instr.rows, 16, "rows");
  require_fits(instr.dst_stride, 16, "dst_stride");
  require_fits(instr.src0_stride, 16, "src0_stride");
  require_fits(instr.shift, 8, "shift");
  if (instr.scale < -32768 || instr.scale > 32767) {
    throw EncodeError("scale does not fit in 16 bits");
  }

  uint32_t shape = 0;
  uint32_t word6 = 0;
  if (instr.op == Opcode::kMatmul) {
    require_fits(instr.k, 8, "k");
    require_fits(instr.n, 8, "n");
    shape = instr.rows | (instr.k << 16) | (instr.n << 24);
    word6 = instr.bias;
  } else {
    require_fits(instr.cols, 16, "cols");
    require_fits(instr.src1_stride, 16, "src1_stride");
    shape = instr.rows | (instr.cols << 16);
    word6 = instr.src1_stride;
  }

  write_word(out, 0,
             static_cast<uint32_t>(instr.op) |
                 (static_cast<uint32_t>(instr.flags) << 8) |
                 (static_cast<uint32_t>(instr.in_type) << 16) |
                 (static_cast<uint32_t>(instr.out_type) << 24));
  write_word(out, 1, instr.dst);
  write_word(out, 2, instr.src0);
  write_word(out, 3, instr.src1);
  write_word(out, 4, shape);
  write_word(out, 5, instr.dst_stride | (instr.src0_stride << 16));
  write_word(out, 6, word6);
  write_word(out, 7,
             (static_cast<uint32_t>(instr.scale) & 0xFFFFU) | (instr.shift << 16));
}

Instr decode(std::span<const uint8_t, kInstrBytes> in) {
  Instr instr;
  const uint32_t word0 = read_word(in, 0);
  const auto op = word0 & 0xFF;
  if (op >= kNumOpcodes) {
    throw EncodeError("unknown opcode " + std::to_string(op));
  }
  instr.op = static_cast<Opcode>(op);
  instr.flags = static_cast<uint8_t>(word0 >> 8);
  const auto in_type = (word0 >> 16) & 0xFF;
  const auto out_type = (word0 >> 24) & 0xFF;
  if (in_type > 2 || out_type > 2) {
    throw EncodeError("unknown data type");
  }
  instr.in_type = static_cast<DType>(in_type);
  instr.out_type = static_cast<DType>(out_type);
  instr.dst = read_word(in, 1);
  instr.src0 = read_word(in, 2);
  instr.src1 = read_word(in, 3);
  const uint32_t shape = read_word(in, 4);
  instr.rows = shape & 0xFFFF;
  if (instr.op == Opcode::kMatmul) {
    instr.k = (shape >> 16) & 0xFF;
    instr.n = shape >> 24;
    instr.bias = read_word(in, 6);
  } else {
    instr.cols = shape >> 16;
    instr.src1_stride = read_word(in, 6) & 0xFFFF;
  }
  const uint32_t strides = read_word(in, 5);
  instr.dst_stride = strides & 0xFFFF;
  instr.src0_stride = strides >> 16;
  const uint32_t word7 = read_word(in, 7);
  instr.scale = static_cast<int16_t>(word7 & 0xFFFF);
  instr.shift = (word7 >> 16) & 0xFF;
  return instr;
}

std::vector<uint8_t> encode_program(const std::vector<Instr>& program) {
  std::vector<uint8_t> bytes(program.size() * kInstrBytes);
  for (size_t i = 0; i < program.size(); ++i) {
    encode(program[i], std::span<uint8_t, kInstrBytes>(bytes.data() + i * kInstrBytes,
                                                       kInstrBytes));
  }
  return bytes;
}

std::vector<Instr> decode_program(std::span<const uint8_t> bytes) {
  if (bytes.size() % kInstrBytes != 0) {
    throw EncodeError("program size is not a multiple of 32 bytes");
  }
  std::vector<Instr> program;
  program.reserve(bytes.size() / kInstrBytes);
  for (size_t offset = 0; offset < bytes.size(); offset += kInstrBytes) {
    program.push_back(decode(
        std::span<const uint8_t, kInstrBytes>(bytes.data() + offset, kInstrBytes)));
  }
  return program;
}

std::string disassemble(const Instr& instr) {
  std::ostringstream out;
  out << opcode_name(instr.op);
  auto field = [&](const char* name, uint32_t value) {
    out << ' ' << name << '=' << value;
  };
  auto address = [&](const char* name, uint32_t value) {
    out << ' ' << name << '=' << hex(value);
  };
  auto strides = [&](bool src1) {
    if (instr.dst_stride != 0) field("dst_stride", instr.dst_stride);
    if (instr.src0_stride != 0) field("src0_stride", instr.src0_stride);
    if (src1 && instr.src1_stride != 0) field("src1_stride", instr.src1_stride);
  };

  switch (instr.op) {
    case Opcode::kHalt:
    case Opcode::kSync:
      break;
    case Opcode::kLoad:
    case Opcode::kStore:
    case Opcode::kDma:
      address("dst", instr.dst);
      address("src0", instr.src0);
      field("rows", instr.rows);
      field("cols", instr.cols);
      strides(false);
      break;
    case Opcode::kMatmul:
      address("dst", instr.dst);
      address("src0", instr.src0);
      address("src1", instr.src1);
      field("m", instr.rows);
      field("k", instr.k);
      field("n", instr.n);
      out << " type=" << dtype_name(instr.in_type);
      strides(false);
      if (instr.has(flag::kBias)) address("bias", instr.bias);
      if (instr.has(flag::kRequant)) {
        out << " out=" << dtype_name(instr.out_type);
        out << " scale=" << instr.scale;
        field("shift", instr.shift);
      }
      break;
    case Opcode::kAdd:
      address("dst", instr.dst);
      address("src0", instr.src0);
      address("src1", instr.src1);
      field("rows", instr.rows);
      field("cols", instr.cols);
      strides(true);
      break;
    case Opcode::kRelu:
      address("dst", instr.dst);
      address("src0", instr.src0);
      field("rows", instr.rows);
      field("cols", instr.cols);
      strides(false);
      break;
    case Opcode::kRequant:
      address("dst", instr.dst);
      address("src0", instr.src0);
      field("rows", instr.rows);
      field("cols", instr.cols);
      out << " out=" << dtype_name(instr.out_type);
      out << " scale=" << instr.scale;
      field("shift", instr.shift);
      strides(false);
      break;
  }
  if (instr.has(flag::kAccumulate)) out << " acc";
  if (instr.has(flag::kBroadcast)) out << " bcast";
  if (instr.has(flag::kRelu)) out << " relu";
  return out.str();
}

}  // namespace accel
