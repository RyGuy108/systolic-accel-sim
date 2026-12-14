cmake_minimum_required(VERSION 3.20)

project(systolic_accel_sim VERSION 0.1.0 LANGUAGES CXX)

option(ACCEL_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(ACCEL_BUILD_TESTS "Build the test suite" ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_library(accel_core
  src/assembler.cpp
  src/cycle.cpp
  src/functional.cpp
  src/isa.cpp
  src/memory.cpp
  src/ops.cpp
  src/program_io.cpp
  src/runtime.cpp
)
target_include_directories(accel_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_features(accel_core PUBLIC cxx_std_20)
set_target_properties(accel_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
find_package(Threads REQUIRED)
target_link_libraries(accel_core PUBLIC Threads::Threads)

# Shared library with a C ABI, loaded by the Python front end through ctypes.
add_library(accelrt SHARED src/c_api.cpp)
target_link_libraries(accelrt PRIVATE accel_core)

add_executable(accelsim src/main.cpp)
target_link_libraries(accelsim PRIVATE accel_core)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  foreach(target accel_core accelsim accelrt)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
  endforeach()
  if(ACCEL_ENABLE_SANITIZERS)
    set(SANITIZER_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_compile_options(accel_core PUBLIC ${SANITIZER_FLAGS})
    target_link_options(accel_core PUBLIC -fsanitize=address,undefined)
  endif()
endif()

include(CTest)
if(BUILD_TESTING AND ACCEL_BUILD_TESTS)
  add_executable(accel_unit_tests tests/unit_tests.cpp)
  target_link_libraries(accel_unit_tests PRIVATE accel_core)
  add_test(NAME unit COMMAND accel_unit_tests)

  # NumPy cross-checks drive the accelsim binary from Python.
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy, pytest"
                    RESULT_VARIABLE ACCEL_HAVE_NUMPY OUTPUT_QUIET ERROR_QUIET)
    if(ACCEL_HAVE_NUMPY EQUAL 0)
      add_test(NAME numpy_reference
               COMMAND "${Python3_EXECUTABLE}" -m pytest -q
                       "${CMAKE_CURRENT_SOURCE_DIR}/tests/python"
               WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
      # A sanitizer build of the shared library cannot be loaded into a plain
      # Python process, so those tests skip the runtime and compiler checks.
      if(ACCEL_ENABLE_SANITIZERS)
        set(ACCEL_RT_FOR_TESTS "none")
      else()
        set(ACCEL_RT_FOR_TESTS "$<TARGET_FILE:accelrt>")
      endif()
      set_tests_properties(numpy_reference PROPERTIES
                           ENVIRONMENT "ACCELSIM=$<TARGET_FILE:accelsim>;ACCEL_RT_LIB=${ACCEL_RT_FOR_TESTS}"
                           TIMEOUT 900)
    else()
      message(STATUS "numpy/pytest not found: skipping the NumPy reference tests")
    endif()
  endif()
endif()
