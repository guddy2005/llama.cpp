add_library(parkville_core STATIC
    src/parkville.cpp
)

target_include_directories(parkville_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(parkville_core PUBLIC cxx_std_17)
