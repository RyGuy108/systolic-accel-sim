// accelsim: command-line front end for the simulators.
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "cycle.hpp"
#include "functional.hpp"
#include "isa.hpp"
#include "memory.hpp"
#include "program_io.hpp"

namespace {

constexpr const char* kUsage = R"(usage:
  accelsim run PROGRAM [options]     run a .s/.asm or binary program
      --init FILE@ADDR               copy FILE into memory at ADDR first (repeatable)
      --dump ADDR:LENGTH:FILE        write memory to FILE after the run (repeatable)
      --mode cycle|functional        cycle-level timing (default) or results only
      --trace FILE                   write a Chrome trace (chrome://tracing, Perfetto)
      --stats-json FILE              write cycle statistics as JSON
      --dram-latency N               DRAM latency in cycles (default 100)
      --dma-bandwidth N              DMA bytes per cycle (default 16)
  accelsim asm SOURCE.s -o OUT.bin   assemble to the 32-byte binary encoding
  accelsim disasm PROGRAM            print a program as assembly
)";

struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

uint32_t parse_address(const std::string& text) {
  size_t used = 0;
  const unsigned long value = std::stoul(text, &used, 0);
  if (used != text.size() || value > UINT32_MAX) {
    throw UsageError("bad address '" + text + "'");
  }
  return static_cast<uint32_t>(value);
}

struct Dump {
  uint32_t address;
  uint32_t length;
  std::string path;
};

int run_command(const std::vector<std::string>& args) {
  if (args.empty()) throw UsageError("run needs a program");
  const auto program = accel::load_program(args[0]);
  accel::Memory memory;
  std::vector<Dump> dumps;
  std::string mode = "cycle";
  std::string trace_path;
  std::string stats_path;
  accel::TimingConfig config;
  for (size_t i = 1; i < args.size(); ++i) {
    const std::string& flag = args[i];
    if (i + 1 >= args.size()) throw UsageError(flag + " needs a value");
    const std::string& value = args[++i];
    if (flag == "--init") {
      const auto at = value.rfind('@');
      if (at == std::string::npos) throw UsageError("--init takes FILE@ADDR");
      memory.write(parse_address(value.substr(at + 1)),
                   accel::read_file(value.substr(0, at)));
    } else if (flag == "--dump") {
      const auto first = value.find(':');
      const auto second = value.find(':', first + 1);
      if (first == std::string::npos || second == std::string::npos) {
        throw UsageError("--dump takes ADDR:LENGTH:FILE");
      }
      dumps.push_back({parse_address(value.substr(0, first)),
                       parse_address(value.substr(first + 1, second - first - 1)),
                       value.substr(second + 1)});
    } else if (flag == "--mode") {
      if (value != "cycle" && value != "functional") {
        throw UsageError("--mode is cycle or functional");
      }
      mode = value;
    } else if (flag == "--trace") {
      trace_path = value;
    } else if (flag == "--stats-json") {
      stats_path = value;
    } else if (flag == "--dram-latency") {
      config.dram_latency = parse_address(value);
    } else if (flag == "--dma-bandwidth") {
      config.dma_bytes_per_cycle = parse_address(value);
      if (config.dma_bytes_per_cycle == 0) throw UsageError("bandwidth must be > 0");
    } else {
      throw UsageError("unknown option " + flag);
    }
  }

  if (mode == "functional") {
    if (!trace_path.empty() || !stats_path.empty()) {
      throw UsageError("--trace and --stats-json need --mode cycle");
    }
    accel::FunctionalSim sim(memory);
    const auto stats = sim.run(program);
    std::cout << "instructions " << stats.instructions << "\nmacs " << stats.macs
              << "\nbytes_copied " << stats.bytes_copied << '\n';
  } else {
    accel::CycleSim sim(memory, config);
    if (!trace_path.empty()) sim.enable_trace();
    const auto stats = sim.run(program);
    std::cout << stats.to_text();
    if (!trace_path.empty()) {
      const auto json = sim.trace().to_json();
      accel::write_file(trace_path, std::vector<uint8_t>(json.begin(), json.end()));
    }
    if (!stats_path.empty()) {
      const auto json = stats.to_json() + "\n";
      accel::write_file(stats_path, std::vector<uint8_t>(json.begin(), json.end()));
    }
  }
  for (const auto& dump : dumps) {
    accel::write_file(dump.path, memory.read(dump.address, dump.length));
  }
  return 0;
}

int asm_command(const std::vector<std::string>& args) {
  if (args.size() != 3 || args[1] != "-o") throw UsageError("asm takes SOURCE -o OUT");
  accel::write_file(args[2], accel::encode_program(accel::load_program(args[0])));
  return 0;
}

int disasm_command(const std::vector<std::string>& args) {
  if (args.size() != 1) throw UsageError("disasm takes one program");
  for (const auto& instr : accel::load_program(args[0])) {
    std::cout << accel::disassemble(instr) << '\n';
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<std::string> all(argv + 1, argv + argc);
  if (all.empty() || all[0] == "-h" || all[0] == "--help") {
    std::cout << kUsage;
    return all.empty() ? 2 : 0;
  }
  const std::vector<std::string> rest(all.begin() + 1, all.end());
  try {
    if (all[0] == "run") return run_command(rest);
    if (all[0] == "asm") return asm_command(rest);
    if (all[0] == "disasm") return disasm_command(rest);
    throw UsageError("unknown command " + all[0]);
  } catch (const UsageError& error) {
    std::cerr << "accelsim: " << error.what() << '\n' << kUsage;
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "accelsim: " << error.what() << '\n';
    return 1;
  }
}
