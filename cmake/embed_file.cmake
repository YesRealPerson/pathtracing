# UNREVIEWED CLAUDE CODE
# Turns a binary file into a C++ source file holding its bytes, so the
# compiled OptiX programs live inside pathtracer.exe instead of a separate
# file that has to be found at runtime.
#
# Usage: cmake -DINPUT=<file> -DOUTPUT=<file.cpp> -DNAME=<symbol> -P embed_file.cmake
# Defines:  extern "C" const unsigned char <NAME>_data[];
#           extern "C" const size_t <NAME>_size;

file(READ "${INPUT}" hex HEX)
file(SIZE "${INPUT}" size)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
# Break into lines of 32 bytes so the generated file stays editor-friendly
string(REGEX REPLACE "((0x..,){32})" "\\1\n" bytes "${bytes}")

file(WRITE "${OUTPUT}"
"// Generated from ${INPUT} by cmake/embed_file.cmake. Do not edit.
#include <cstddef>
extern \"C\" const unsigned char ${NAME}_data[] = {
${bytes}
};
extern \"C\" const size_t ${NAME}_size = ${size};
")
# END UNREVIEWED CLAUDE CODE
