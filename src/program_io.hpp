#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "isa.hpp"

namespace accel {

std::vector<uint8_t> read_file(const std::string& path);
void write_file(const std::string& path, const std::vector<uint8_t>& bytes);

// Assembles .s/.asm files and decodes anything else as a binary program.
std::vector<Instr> load_program(const std::string& path);

}  // namespace accel
