# Turn src/kernels.cl into a C string header (kernels_cl.h).
# SPDX-License-Identifier: Unlicense
file(READ "${IN}" content)
string(REPLACE "\\" "\\\\" content "${content}")
string(REPLACE "\"" "\\\"" content "${content}")
string(REPLACE "\n" "\\n\"\n\"" content "${content}")
file(WRITE "${OUT}" "/* Generated from kernels.cl. */\nstatic const char kernels_cl[] =\n\"${content}\";\n")
