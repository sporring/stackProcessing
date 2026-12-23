# SPDX-License-Identifier: MPL-2.0
cmake_minimum_required(VERSION 3.16)

project(StackProcessingLowLevel LANGUAGES CXX)

if(NOT DEFINED STACKPROCESSING_NATIVE_OUTPUT_DIR)
    set(STACKPROCESSING_NATIVE_OUTPUT_DIR "${CMAKE_CURRENT_LIST_DIR}/../lib")
endif()

add_library(lowlevel SHARED lowlevel.cpp)
target_compile_features(lowlevel PRIVATE cxx_std_17)

if(WIN32)
    find_package(TIFF CONFIG QUIET)

    if(TARGET TIFF::TIFF)
        target_link_libraries(lowlevel PRIVATE TIFF::TIFF)
    else()
        find_path(TIFF_INCLUDE_DIR tiffio.h)
        find_library(TIFF_LIBRARY NAMES tiff libtiff)

        if(NOT TIFF_INCLUDE_DIR OR NOT TIFF_LIBRARY)
            message(FATAL_ERROR "Could not find libtiff on Windows. Install tiff with vcpkg and pass -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake, or set TIFF_INCLUDE_DIR and TIFF_LIBRARY.")
        endif()

        target_include_directories(lowlevel PRIVATE "${TIFF_INCLUDE_DIR}")
        target_link_libraries(lowlevel PRIVATE "${TIFF_LIBRARY}")
    endif()
else()
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(TIFF REQUIRED IMPORTED_TARGET libtiff-4)
    target_link_libraries(lowlevel PRIVATE PkgConfig::TIFF)
endif()

set_target_properties(
    lowlevel
    PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${STACKPROCESSING_NATIVE_OUTPUT_DIR}"
        LIBRARY_OUTPUT_DIRECTORY "${STACKPROCESSING_NATIVE_OUTPUT_DIR}"
        ARCHIVE_OUTPUT_DIRECTORY "${STACKPROCESSING_NATIVE_OUTPUT_DIR}"
)

if(MSVC)
    target_compile_options(lowlevel PRIVATE /O2)
else()
    target_compile_options(lowlevel PRIVATE -O3)
endif()
