cmake_minimum_required(VERSION 3.16)

project(whisper_mic C CXX)

option(WHISPER_MIC_USE_GPU   "Enable GPU (Metal) backend" ON)
option(WHISPER_MIC_USE_FLASH "Enable flash attention"     ON)
option(WHISPER_MIC_BUILD_RUN "Add 'run' target for convenience" ON)

# whisper.cpp repository reference (external, not included in this project)
# See: https://github.com/ggml-org/whisper.cpp.git
set(WHISPER_ROOT    "https://github.com/ggml-org/whisper.cpp.git" CACHE PATH "Path to whisper.cpp root (external repo)")

# Note: whisper libraries and headers are expected to be available system-wide
# or built separately. The whisper_mic executable links against pre-built
# libwhisper and libggml dylibs/so files.

set(WHISPER_INCLUDE "/usr/local/include")
set(WHISPER_EXAMPLES "/usr/local/examples")
set(WHISPER_GGML_INCLUDE "/usr/local/ggml/include")

set(WHISPER_LIB_DIR "/usr/local/lib" CACHE PATH "Directory containing built whisper/libggml dylibs")

set(WHISPER_MODEL_DEFAULT "$HOME/models/whisper-base.en.bin")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (APPLE)
    add_compile_options(-Wall -Wextra -O2)
endif()

include_directories(
    ${WHISPER_INCLUDE}
    ${WHISPER_EXAMPLES}
    ${WHISPER_GGML_INCLUDE}
)

set(SOURCES whisper_mic.cpp)

add_executable(whisper_mic ${SOURCES})

if (APPLE)
    target_link_libraries(whisper_mic PRIVATE
        ${WHISPER_LIB_DIR}/libwhisper.dylib
        ${WHISPER_LIB_DIR}/libggml-metal.dylib
        ${WHISPER_LIB_DIR}/libggml-cpu.dylib
        ${WHISPER_LIB_DIR}/libggml-base.dylib
        ${WHISPER_LIB_DIR}/libggml.dylib
    )
    target_link_libraries(whisper_mic PRIVATE
        /System/Library/Frameworks/Accelerate.framework
        /System/Library/Frameworks/CoreFoundation.framework
        /System/Library/Frameworks/CoreAudio.framework
        /System/Library/Frameworks/AudioUnit.framework
    )
else()
    target_link_libraries(whisper_mic PRIVATE
        ${WHISPER_LIB_DIR}/libwhisper.so
        ${WHISPER_LIB_DIR}/libggml-metal.so
        ${WHISPER_LIB_DIR}/libggml-cpu.so
        ${WHISPER_LIB_DIR}/libggml-base.so
        ${WHISPER_LIB_DIR}/libggml.so
        m pthread dl
    )
endif()

if (APPLE)
    set_target_properties(whisper_mic PROPERTIES
        BUILD_RPATH "${WHISPER_LIB_DIR}"
        INSTALL_RPATH "${WHISPER_LIB_DIR}"
    )
endif()

if (WHISPER_MIC_BUILD_RUN AND APPLE)
    add_custom_target(run
        COMMAND ${CMAKE_COMMAND} -E env
            DYLD_LIBRARY_PATH="${WHISPER_LIB_DIR}"
            $<TARGET_FILE:whisper_mic>
            -m "${WHISPER_MODEL_DEFAULT}"
        WORKING_DIRECTORY "."
        COMMENT "Running whisper_mic (Ctrl+C to stop)"
    )
endif()
