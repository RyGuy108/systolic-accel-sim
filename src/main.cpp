// accelsim: command-line front end for the simulators.
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "functional.hpp"
#include "isa.hpp"
#include "memory.hpp"
#include "program_io.hpp"

namespace {

constexpr const char* kUsage = R"(usage:
  accelsim run PROGRAM [options]     run a .s/.asm or binary program
      --init FILE@ADDR               copy FILE into memory at ADDR first (repeatable)
      --dump ADDR:LENGTH:FILE        write memory to FILE after the run (repeatable)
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
    } else {
      throw UsageError("unknown option " + flag);
    }
  }

  accel::FunctionalSim sim(memory);
  const auto stats = sim.run(program);
  std::cout << "instructions " << stats.instructions << "\nmacs " << stats.macs
            << "\nbytes_copied " << stats.bytes_copied << '\n';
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
