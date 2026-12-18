# libyolocl: YOLO inference with OpenCL, and the yolocl command.
# SPDX-License-Identifier: Unlicense
cmake_minimum_required(VERSION 3.16)
project(yolocl VERSION 0.2.0 LANGUAGES C)

include(GNUInstallDirs)
set(SOVERSION 0)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(OpenCL REQUIRED)
find_package(GDAL REQUIRED)
find_package(OpenMP COMPONENTS C)
option(YOLOCL_BUILD_TESTS "Build the test programs" ON)
option(YOLOCL_WITH_BLAS "Host sgemm convolution for CPU devices (OpenBLAS)" ON)
if(YOLOCL_WITH_BLAS)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(OPENBLAS IMPORTED_TARGET openblas)
  if(NOT OPENBLAS_FOUND)
    message(FATAL_ERROR "OpenBLAS not found: install libopenblas-dev, or "
                        "configure with -DYOLOCL_WITH_BLAS=OFF (CPU devices "
                        "then use the much slower OpenCL convolution)")
  endif()
endif()

add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
  COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.cl
          -DOUT=${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernels.cmake
  DEPENDS src/kernels.cl cmake/embed_kernels.cmake
  COMMENT "Embedding OpenCL kernels")

add_library(yolocl SHARED
  src/engine.c src/json.c src/preprocess.c src/decode.c src/predict.c
  src/polygon.c src/image.c src/output.c src/hostconv.c
  ${CMAKE_CURRENT_BINARY_DIR}/kernels_cl.h)
target_include_directories(yolocl
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
         $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE src ${CMAKE_CURRENT_BINARY_DIR})
target_compile_definitions(yolocl PRIVATE _GNU_SOURCE)
target_compile_options(yolocl PRIVATE -Wall -Wextra -Wno-unused-parameter
                       -Wno-sign-compare)
target_link_libraries(yolocl PRIVATE OpenCL::OpenCL GDAL::GDAL m)
if(OpenMP_C_FOUND)
  target_link_libraries(yolocl PRIVATE OpenMP::OpenMP_C)
endif()
if(YOLOCL_WITH_BLAS)
  target_compile_definitions(yolocl PRIVATE YOLOCL_HAVE_CBLAS)
  target_link_libraries(yolocl PRIVATE PkgConfig::OPENBLAS)
endif()
set_target_properties(yolocl PROPERTIES
  VERSION ${PROJECT_VERSION} SOVERSION ${SOVERSION}
  C_VISIBILITY_PRESET hidden)

add_executable(yolocl-cli cli/yolocl.c)
target_link_libraries(yolocl-cli PRIVATE yolocl)
target_compile_definitions(yolocl-cli PRIVATE _GNU_SOURCE)
set_target_properties(yolocl-cli PROPERTIES OUTPUT_NAME yolocl)

if(YOLOCL_BUILD_TESTS)
  add_executable(test_forward tests/test_forward.c)
  target_link_libraries(test_forward PRIVATE yolocl)
  target_compile_definitions(test_forward PRIVATE _GNU_SOURCE)
endif()

configure_file(yolocl.pc.in yolocl.pc @ONLY)

install(TARGETS yolocl EXPORT yoloclTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
include(CMakePackageConfigHelpers)
set(YOLOCL_CMAKEDIR ${CMAKE_INSTALL_LIBDIR}/cmake/yolocl)
install(EXPORT yoloclTargets NAMESPACE yolocl:: DESTINATION ${YOLOCL_CMAKEDIR})
configure_package_config_file(cmake/yoloclConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/yoloclConfig.cmake
  INSTALL_DESTINATION ${YOLOCL_CMAKEDIR})
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/yoloclConfigVersion.cmake
  COMPATIBILITY SameMinorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/yoloclConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/yoloclConfigVersion.cmake
        DESTINATION ${YOLOCL_CMAKEDIR})
install(TARGETS yolocl-cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/yolocl.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/yolocl.pc
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
install(PROGRAMS tools/yolocl-export.py DESTINATION ${CMAKE_INSTALL_BINDIR}
        RENAME yolocl-export)
install(FILES doc/yolocl.1 doc/yolocl-export.1
        DESTINATION ${CMAKE_INSTALL_MANDIR}/man1 OPTIONAL)
install(FILES doc/libyolocl.3 DESTINATION ${CMAKE_INSTALL_MANDIR}/man3)
install(DIRECTORY DESTINATION ${CMAKE_INSTALL_DATADIR}/yolocl/models)
