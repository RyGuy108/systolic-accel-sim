#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "assembler.hpp"
#include "functional.hpp"
#include "isa.hpp"
#include "memory.hpp"
#include "ops.hpp"

namespace {

int failures = 0;

void check(bool condition, const std::string& description) {
  if (!condition) {
    std::cerr << "FAIL: " << description << '\n';
    ++failures;
  }
}

template <typename Error, typename Fn>
void expect_throw(Fn&& fn, const std::string& description) {
  try {
    fn();
    check(false, description);
  } catch (const Error&) {
    check(true, description);
  }
}

using accel::Instr;
using accel::Opcode;

void test_encode_round_trip() {
  const auto program = accel::assemble(R"(
    .equ S 0x80000000
    load dst=S src0=0x40 rows=3 cols=17 dst_stride=32 src0_stride=20
    dma dst=0x100 src0=S+0x200 rows=1 cols=64
    sync
    matmul dst=S+0x400 src0=S src1=S+0x100 m=300 k=5 n=7 type=i16 acc
    matmul dst=S+0x800 src0=S src1=S+0x100 m=4 k=8 n=8 bias=S+0x40 out=i8 scale=-77 shift=12 relu
    add dst=S src0=S+4 src1=S+8 rows=2 cols=3 src1_stride=12 bcast
    relu dst=S src0=S rows=1 cols=9
    requant dst=S src0=S+0x100 rows=4 cols=10 out=i16 scale=1234 shift=20 relu
    halt
  )");
  check(program.size() == 9, "assembler reads every line");
  const auto decoded = accel::decode_program(accel::encode_program(program));
  check(decoded == program, "binary encoding round-trips");
  std::string text;
  for (const auto& instr : program) text += accel::disassemble(instr) + "\n";
  check(accel::assemble(text) == program, "disassembly assembles back to the same program");
  check(program[4].has(accel::flag::kBias) && program[4].has(accel::flag::kRequant),
        "bias= and out= turn on the matmul epilogue");
}

void test_assembler_errors() {
  expect_throw<accel::AsmError>([] { accel::assemble("jump dst=1"); }, "unknown opcode");
  expect_throw<accel::AsmError>([] { accel::assemble("load dst=nope"); }, "unknown symbol");
  expect_throw<accel::AsmError>([] { accel::assemble("matmul k=300"); }, "k must fit 8 bits");
  expect_throw<accel::AsmError>([] { accel::assemble("relu wat"); }, "unknown flag");
}

void test_requantize() {
  using accel::DType;
  check(accel::requantize(5, 1, 1, false, DType::kI8) == 3, "2.5 rounds half up to 3");
  check(accel::requantize(-5, 1, 1, false, DType::kI8) == -2, "-2.5 rounds half up to -2");
  check(accel::requantize(1000, 1, 0, false, DType::kI8) == 127, "saturates high");
  check(accel::requantize(-1000, 1, 0, false, DType::kI8) == -128, "saturates low");
  check(accel::requantize(-40, 3, 2, true, DType::kI16) == 0, "relu clamps at zero");
  check(accel::requantize(1 << 30, 32767, 40, false, DType::kI16) == 32,
        "64-bit product does not overflow");
}

void test_memory_bounds() {
  accel::Memory memory(1024, 256);
  check(memory.region_of(0x10) == accel::Region::kDram, "low addresses are DRAM");
  check(memory.region_of(accel::kSpmBase + 255) == accel::Region::kSpm, "scratchpad end");
  expect_throw<accel::MemoryError>([&] { (void)memory.region_of(4096); }, "unmapped");
  expect_throw<accel::MemoryError>([&] { (void)memory.bytes(accel::kSpmBase + 250, 8); },
                                   "access past scratchpad end");
  expect_throw<accel::MemoryError>(
      [&] { (void)memory.check_2d(accel::kSpmBase, 4, 64, 80); }, "2D access past end");
}

void test_validation() {
  accel::Memory memory(1 << 16, 1 << 12);
  auto bad = [&](const char* source, const char* description) {
    expect_throw<std::invalid_argument>(
        [&] { accel::validate(accel::assemble(source).at(0), memory); }, description);
  };
  bad("load dst=0x0 src0=0x100 rows=1 cols=4", "load must target the scratchpad");
  bad("store dst=0x80000000 src0=0x80000040 rows=1 cols=4", "store must target DRAM");
  bad("matmul dst=0x80000000 src0=0x80000000 src1=0x80000000 m=1 k=9 n=1", "k <= 8");
  bad("matmul dst=0x0 src0=0x80000000 src1=0x80000000 m=1 k=1 n=1", "matmul in SPM");
  bad("matmul dst=0x80000000 src0=0x80000000 src1=0x80000000 m=1 k=1 n=1 out=i8 acc",
      "no accumulate into requantized output");
}

std::vector<uint8_t> random_bytes(std::mt19937& rng, size_t count) {
  std::uniform_int_distribution<int> byte(0, 255);
  std::vector<uint8_t> bytes(count);
  for (auto& b : bytes) b = static_cast<uint8_t>(byte(rng));
  return bytes;
}

void test_functional_matmul() {
  std::mt19937 rng(7);
  accel::Memory memory(1 << 16, 1 << 14);
  const auto a = random_bytes(rng, 20 * 8);
  const auto w = random_bytes(rng, 64);
  memory.write(0x0, a);
  memory.write(0x400, w);
  const auto program = accel::assemble(R"(
    load dst=0x80000000 src0=0x0 rows=20 cols=8
    load dst=0x80000400 src0=0x400 rows=8 cols=8
    matmul dst=0x80001000 src0=0x80000000 src1=0x80000400 m=20 k=8 n=8
    matmul dst=0x80001000 src0=0x80000000 src1=0x80000400 m=20 k=8 n=8 acc
    store dst=0x2000 src0=0x80001000 rows=20 cols=32
    halt
  )");
  accel::FunctionalSim sim(memory);
  const auto stats = sim.run(program);
  check(stats.instructions == 6 && stats.macs == 2 * 20 * 64, "stats count work");
  bool all_match = true;
  for (int m = 0; m < 20; ++m) {
    for (int n = 0; n < 8; ++n) {
      int32_t expected = 0;
      for (int k = 0; k < 8; ++k) {
        expected += static_cast<int8_t>(a[static_cast<size_t>(m * 8 + k)]) *
                    static_cast<int8_t>(w[static_cast<size_t>(k * 8 + n)]);
      }
      const auto got = accel::load_element(
          memory.bytes(static_cast<uint32_t>(0x2000 + (m * 8 + n) * 4), 4).data(),
          accel::DType::kI32);
      all_match = all_match && got == 2 * expected;
    }
  }
  check(all_match, "matmul with accumulate matches a direct loop");
}

void test_functional_errors() {
  accel::Memory memory(1 << 12, 1 << 12);
  accel::FunctionalSim sim(memory);
  expect_throw<accel::SimError>([&] { sim.run(accel::assemble("sync")); },
                                "running off the end is an error");
  try {
    sim.run(accel::assemble("sync\nload dst=0x10 src0=0x0 rows=1 cols=1\nhalt"));
    check(false, "bad load is reported");
  } catch (const accel::SimError& error) {
    check(error.pc == 1, "error carries the failing pc");
  }
}

}  // namespace

int main() {
  test_encode_round_trip();
  test_assembler_errors();
  test_requantize();
  test_memory_bounds();
  test_validation();
  test_functional_matmul();
  test_functional_errors();
  if (failures == 0) std::cout << "all unit tests passed\n";
  return failures == 0 ? 0 : 1;
}
