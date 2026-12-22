cmake_minimum_required(VERSION 3.16)
project(bs_id LANGUAGES CXX)
option(BSID_WITH_MPI "MPI support for nonrotating data" OFF)
add_executable(bs_id bs_id.cpp)
target_compile_features(bs_id PRIVATE cxx_std_17)
if(BSID_WITH_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_compile_definitions(bs_id PRIVATE BSID_REQUIRE_MPI=1)
  target_link_libraries(bs_id PRIVATE MPI::MPI_CXX)
endif()

option(BSID_ENABLE_CLANG_FORMAT "Enable format and check-format targets" OFF)
if(BSID_ENABLE_CLANG_FORMAT)
  find_program(BSID_CLANG_FORMAT NAMES clang-format clang-format-22 clang-format-21
    clang-format-20 clang-format-19 clang-format-18 clang-format-17 clang-format-16
    clang-format-15 clang-format-14)
  if(NOT BSID_CLANG_FORMAT)
    message(FATAL_ERROR "Set -DBSID_CLANG_FORMAT=/path/to/clang-format or disable BSID_ENABLE_CLANG_FORMAT")
  endif()
  foreach(action IN ITEMS format check-format)
    add_custom_target(${action}
      COMMAND "${CMAKE_COMMAND}" -E env "CLANG_FORMAT=${BSID_CLANG_FORMAT}"
              sh "${CMAKE_CURRENT_SOURCE_DIR}/format.sh" "${action}"
      COMMENT "Running clang-format (${action}) on bs_id sources"
      VERBATIM)
  endforeach()
endif()
