#include "program_io.hpp"

#include <fstream>
#include <iterator>
#include <stdexcept>

#include "assembler.hpp"

namespace accel {

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_file(const std::string& path, const std::vector<uint8_t>& bytes) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("cannot write " + path);
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
}

std::vector<Instr> load_program(const std::string& path) {
  const auto bytes = read_file(path);
  const bool is_text = path.ends_with(".s") || path.ends_with(".asm");
  if (is_text) {
    return assemble(std::string_view(reinterpret_cast<const char*>(bytes.data()),
                                     bytes.size()));
  }
  return decode_program(bytes);
}

}  // namespace accel
