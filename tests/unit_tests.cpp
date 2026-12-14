#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "assembler.hpp"
#include "cycle.hpp"
#include "functional.hpp"
#include "isa.hpp"
#include "memory.hpp"
#include "ops.hpp"
#include "runtime.hpp"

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
  check(accel::assemble(text) == program,
        "disassembly assembles back to the same program");
  check(program[4].has(accel::flag::kBias) && program[4].has(accel::flag::kRequant),
        "bias= and out= turn on the matmul epilogue");
}

void test_assembler_errors() {
  expect_throw<accel::AsmError>([] { accel::assemble("jump dst=1"); },
                                "unknown opcode");
  expect_throw<accel::AsmError>([] { accel::assemble("load dst=nope"); },
                                "unknown symbol");
  expect_throw<accel::AsmError>([] { accel::assemble("matmul k=300"); },
                                "k must fit 8 bits");
  expect_throw<accel::AsmError>([] { accel::assemble("relu wat"); }, "unknown flag");
}

void test_requantize() {
  using accel::DType;
  check(accel::requantize(5, 1, 1, false, DType::kI8) == 3, "2.5 rounds half up to 3");
  check(accel::requantize(-5, 1, 1, false, DType::kI8) == -2,
        "-2.5 rounds half up to -2");
  check(accel::requantize(1000, 1, 0, false, DType::kI8) == 127, "saturates high");
  check(accel::requantize(-1000, 1, 0, false, DType::kI8) == -128, "saturates low");
  check(accel::requantize(-40, 3, 2, true, DType::kI16) == 0, "relu clamps at zero");
  check(accel::requantize(1 << 30, 32767, 40, false, DType::kI16) == 32,
        "64-bit product does not overflow");
}

void test_memory_bounds() {
  accel::Memory memory(1024, 256);
  check(memory.region_of(0x10) == accel::Region::kDram, "low addresses are DRAM");
  check(memory.region_of(accel::kSpmBase + 255) == accel::Region::kSpm,
        "scratchpad end");
  expect_throw<accel::MemoryError>([&] { (void)memory.region_of(4096); }, "unmapped");
  expect_throw<accel::MemoryError>(
      [&] { (void)memory.bytes(accel::kSpmBase + 250, 8); },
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

// ---- Phase 2: cycle-level timing ----

accel::CycleStats run_cycles(const std::string& source, accel::Memory& memory,
                             accel::TimingConfig config = {}) {
  accel::CycleSim sim(memory, config);
  return sim.run(accel::assemble(source));
}

void test_single_tile_hand_count() {
  // Hand count (docs/TIMING.md): 8 weight-load cycles, then m + 2*8 - 1 stream cycles.
  accel::Memory memory(1 << 16, 1 << 14);
  const auto matmul = run_cycles(R"(
    matmul dst=0x80000100 src0=0x80000000 src1=0x80000040 m=8 k=8 n=8
    halt
  )",
                                 memory);
  check(matmul.matrix_busy == 8 + 8 + 15,
        "one 8x8x8 tile keeps the array busy 31 cycles");
  check(matmul.matrix_weight_load == 8, "weight load takes one cycle per array row");
  check(matmul.cycles == 1 + 31, "issue cycle plus the matmul");
  check(matmul.pe_ops == 512 && matmul.macs == 512, "512 useful MACs");

  // Whole phase 1 program: two 8-row loads (100 latency + 8 one-row beats),
  // the matmul, and a 256-byte store (100 + 8 rows * 2 beats).
  const auto program = run_cycles(R"(
    load   dst=0x80000000 src0=0x0 rows=8 cols=8
    load   dst=0x80000040 src0=0x40 rows=8 cols=8
    matmul dst=0x80000100 src0=0x80000000 src1=0x80000040 m=8 k=8 n=8
    store  dst=0x1000 src0=0x80000100 rows=8 cols=32
    halt
  )",
                                  memory);
  check(program.cycles == 1 + 108 + 108 + 31 + 116,
        "full program matches the hand count");
  check(program.dma_bytes == 64 + 64 + 256, "DMA byte count");
}

void test_utilization_grows_with_m() {
  accel::Memory memory(1 << 16, 1 << 16);
  const auto tall = run_cycles(R"(
    matmul dst=0x80004000 src0=0x80000000 src1=0x80003000 m=512 k=8 n=8
    halt
  )",
                               memory);
  check(tall.matrix_busy == 8 + 512 + 15, "m=512 streams for m + 15 cycles");
  const double expected = 512.0 * 64.0 / (64.0 * (8 + 512 + 15));
  check(std::abs(tall.array_active_utilization() - expected) < 1e-12,
        "active utilization is useful MACs over PE-cycles");
  check(tall.array_active_utilization() > 0.95,
        "fill and drain amortize over tall tiles");
}

void test_int16_runs_four_passes() {
  accel::Memory memory(1 << 16, 1 << 14);
  const auto stats = run_cycles(R"(
    matmul dst=0x80001000 src0=0x80000000 src1=0x80000800 m=16 k=8 n=8 type=i16
    halt
  )",
                                memory);
  check(stats.matrix_busy == 4 * (8 + 16 + 15), "int16 is four int8 passes");
  check(stats.macs == 16 * 64 && stats.pe_ops == 4 * 16 * 64, "pass work counted");
}

void test_bank_conflicts_stall_vector_unit() {
  accel::Memory memory(1 << 16, 1 << 14);
  // 8 lanes of int32 = 32 bytes = 4 bank words per operand. Operands 32 bytes
  // apart land in different banks; 64 bytes apart they share all four.
  const auto apart = run_cycles(R"(
    add dst=0x80002000 src0=0x80000000 src1=0x80000020 rows=1 cols=64
    halt
  )",
                                memory);
  const auto clash = run_cycles(R"(
    add dst=0x80002000 src0=0x80000000 src1=0x80000040 rows=1 cols=64
    halt
  )",
                                memory);
  check(apart.vector_bank_stalls == 0,
        "no conflict when operands sit in different banks");
  check(clash.vector_bank_stalls == 8,
        "one stall per beat when both reads hit one bank");
  check(clash.vector_busy == apart.vector_busy + 8, "conflicts cost cycles");
}

void test_dma_overlaps_compute() {
  accel::Memory memory(1 << 20, 1 << 16);
  const std::string compute =
      "matmul dst=0x80008000 src0=0x80000000 src1=0x80007000 m=256 k=8 n=8\n";
  const auto serial = run_cycles(
      "load dst=0x80001000 src0=0x0 rows=1 cols=4096\n" + compute + "halt\n", memory);
  const auto overlapped = run_cycles(
      "dma dst=0x80001000 src0=0x0 rows=1 cols=4096\n" + compute + "sync\nhalt\n",
      memory);
  check(overlapped.cycles < serial.cycles, "async DMA overlaps the matmul");
  check(overlapped.dma_bank_stalls > 0,
        "DMA loses bank ports to the array while overlapping");
}

void test_missing_sync_is_reported() {
  accel::Memory memory(1 << 16, 1 << 14);
  accel::CycleSim sim(memory);
  try {
    sim.run(accel::assemble(R"(
      dma    dst=0x80000000 src0=0x0 rows=8 cols=8
      matmul dst=0x80000100 src0=0x80000000 src1=0x80000040 m=8 k=8 n=8
      halt
    )"));
    check(false, "reading a DMA destination before sync is a hazard");
  } catch (const accel::SimError& error) {
    check(error.pc == 1, "hazard names the instruction that raced");
  }
  const auto fine = run_cycles(R"(
    dma    dst=0x80000000 src0=0x0 rows=8 cols=8
    sync
    matmul dst=0x80000100 src0=0x80000000 src1=0x80000040 m=8 k=8 n=8
    halt
  )",
                               memory);
  check(fine.instructions == 4, "with sync the program runs");
}

std::string random_program(std::mt19937& rng) {
  // Random but legal programs over fixed scratchpad regions:
  // A at 0x0000, W at 0x4000, C at 0x8000 (int32), V at 0xC000, Q at 0xE000.
  std::ostringstream out;
  auto pick = [&](int low, int high) {
    return std::uniform_int_distribution<int>(low, high)(rng);
  };
  out << ".equ S 0x80000000\n";
  out << "load dst=S src0=0x0 rows=1 cols=16384\n";
  out << "load dst=S+0x8000 src0=0x8000 rows=1 cols=24576\n";
  for (int i = 0; i < 12; ++i) {
    switch (pick(0, 4)) {
      case 0: {
        const int m = pick(1, 60);
        const int k = pick(1, 8);
        const int n = pick(1, 8);
        const bool i16 = pick(0, 1) == 1;
        out << "matmul dst=S+0x8000 src0=S+" << pick(0, 64) * 2
            << " src1=S+0x4000 m=" << m << " k=" << k << " n=" << n
            << (i16 ? " type=i16" : " type=i8") << " src0_stride=" << 16 * (i16 ? 2 : 1)
            << (pick(0, 1) ? " acc" : "");
        if (pick(0, 2) == 0) out << " bias=S+0xC000 relu";
        out << '\n';
        if (pick(0, 3) == 0) {
          out << "matmul dst=S+0xE000 src0=S src1=S+0x4000 m=" << m << " k=" << k
              << " n=" << n << " out=i8 scale=" << pick(1, 3000)
              << " shift=" << pick(8, 20) << " relu\n";
        }
        break;
      }
      case 1:
        out << "add dst=S+0xC000 src0=S+0x8000 src1=S+0x8100 rows=" << pick(1, 20)
            << " cols=" << pick(1, 30) << (pick(0, 1) ? " bcast" : "") << '\n';
        break;
      case 2:
        out << "relu dst=S+0x8000 src0=S+0x8000 rows=" << pick(1, 10)
            << " cols=" << pick(1, 40) << '\n';
        break;
      case 3:
        out << "requant dst=S+0xE000 src0=S+0x8000 rows=" << pick(1, 10)
            << " cols=" << pick(1, 40) << " out=" << (pick(0, 1) ? "i8" : "i16")
            << " scale=" << pick(-500, 5000) << " shift=" << pick(0, 24) << '\n';
        break;
      case 4:
        out << "dma dst=0x20000 src0=S+0x8000 rows=" << pick(1, 8)
            << " cols=" << pick(1, 64) << " src0_stride=64\nsync\n";
        break;
    }
  }
  out << "store dst=0x40000 src0=S rows=2 cols=32768\nhalt\n";
  return out.str();
}

void test_cycle_matches_functional() {
  std::mt19937 rng(11);
  bool all_equal = true;
  for (int trial = 0; trial < 40; ++trial) {
    const auto source = random_program(rng);
    const auto data = random_bytes(rng, 0x10000);
    accel::Memory functional_memory(1 << 20, 1 << 16);
    accel::Memory cycle_memory(1 << 20, 1 << 16);
    functional_memory.write(0, data);
    cycle_memory.write(0, data);
    const auto program = accel::assemble(source);
    accel::FunctionalSim(functional_memory).run(program);
    accel::CycleSim(cycle_memory).run(program);
    const bool equal =
        functional_memory.read(0, 1 << 20) == cycle_memory.read(0, 1 << 20) &&
        functional_memory.read(accel::kSpmBase, 1 << 16) ==
            cycle_memory.read(accel::kSpmBase, 1 << 16);
    if (!equal) std::cerr << "mismatch on program:\n" << source;
    all_equal = all_equal && equal;
  }
  check(all_equal,
        "cycle simulator results equal the functional simulator on 40 programs");
}

void test_trace_is_written() {
  accel::Memory memory(1 << 16, 1 << 14);
  accel::CycleSim sim(memory);
  sim.enable_trace();
  sim.run(accel::assemble(R"(
    load   dst=0x80000000 src0=0x0 rows=8 cols=8
    matmul dst=0x80000100 src0=0x80000000 src1=0x80000040 m=8 k=8 n=8
    halt
  )"));
  const auto json = sim.trace().to_json();
  check(json.find("\"traceEvents\"") != std::string::npos, "trace has an event list");
  check(json.find("\"load weights\"") != std::string::npos,
        "trace has the weight load");
  check(json.find("\"stream\"") != std::string::npos, "trace has the stream phase");
}

// ---- Phase 3: runtime ----

void test_allocator() {
  accel::DramAllocator heap(0, 1 << 20);
  const uint32_t a = heap.allocate(100);
  const uint32_t b = heap.allocate(1000, 256);
  const uint32_t c = heap.allocate(10);
  check(a != 0 && a % 64 == 0 && b % 256 == 0, "allocations are aligned and never 0");
  check(b >= a + 100 && c >= b + 1000, "allocations do not overlap");
  const uint64_t before = heap.bytes_free();
  heap.release(b);
  heap.release(a);
  heap.release(c);
  check(heap.live_allocations() == 0, "everything released");
  check(heap.bytes_free() > before && heap.bytes_free() == (1 << 20) - 0x1000,
        "free blocks merge back into one");
  expect_throw<std::invalid_argument>([&] { heap.release(a); },
                                      "double free is caught");
  expect_throw<std::bad_alloc>([&] { (void)heap.allocate(2 << 20); }, "out of memory");
}

void test_device_launch_and_wait() {
  for (const auto mode : {accel::SimMode::kFunctional, accel::SimMode::kCycle}) {
    accel::Device device(mode, {}, 1 << 20);
    const uint32_t buffer = device.alloc(64);
    std::vector<uint8_t> data(64);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i);
    device.write(buffer, data);
    const std::string source =
        "load dst=0x80000000 src0=" + std::to_string(buffer) +
        " rows=1 cols=64\nstore dst=" + std::to_string(buffer + 0) +
        " src0=0x80000020 rows=1 cols=32\nhalt\n";
    const auto first = device.launch(accel::assemble(source));
    const auto second = device.launch(accel::assemble("sync\nhalt\n"));
    const auto result = device.wait(first);
    check(result.ok, "launch succeeds");
    check(device.wait(second).ok, "queued launches run in order");
    std::vector<uint8_t> back(64);
    device.read(buffer, back);
    check(back[0] == 32 && back[31] == 63 && back[32] == 32, "program moved the bytes");
    const auto failing = device.launch(accel::assemble("sync\n"));
    const auto bad = device.wait(failing);
    check(!bad.ok && bad.error.find("without halt") != std::string::npos,
          "launch errors come back through wait");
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
  test_single_tile_hand_count();
  test_utilization_grows_with_m();
  test_int16_runs_four_passes();
  test_bank_conflicts_stall_vector_unit();
  test_dma_overlaps_compute();
  test_missing_sync_is_reported();
  test_cycle_matches_functional();
  test_trace_is_written();
  test_allocator();
  test_device_launch_and_wait();
  if (failures == 0) std::cout << "all unit tests passed\n";
  return failures == 0 ? 0 : 1;
}
