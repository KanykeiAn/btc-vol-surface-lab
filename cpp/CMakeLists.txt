cmake_minimum_required(VERSION 3.16)
project(vslcpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)   # export the C API from the Windows DLL

add_library(vslcpp SHARED src/sabr.cpp src/capi.cpp)
target_include_directories(vslcpp PUBLIC include)
# put the library next to the build root on every platform (Python looks there)
set_target_properties(vslcpp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
  LIBRARY_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR}
  RUNTIME_OUTPUT_DIRECTORY_RELEASE ${CMAKE_BINARY_DIR})

add_executable(test_sabr tests/test_sabr.cpp src/sabr.cpp)
target_include_directories(test_sabr PRIVATE include)

enable_testing()
add_test(NAME sabr COMMAND test_sabr)
