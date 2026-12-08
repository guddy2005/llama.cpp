cmake_minimum_required(VERSION 3.16)
project(parkville-agent VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---- dependencies -------------------------------------------------------
# Prefer the vendored copies in ../vendor (llama.cpp tree) so builds work
# offline and without git. Fall back to FetchContent when absent.
set(PARKVILLE_VENDOR_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../vendor")

if(EXISTS "${PARKVILLE_VENDOR_DIR}/nlohmann/json.hpp"
   AND EXISTS "${PARKVILLE_VENDOR_DIR}/cpp-httplib/httplib.h")
    message(STATUS "Using vendored deps from ${PARKVILLE_VENDOR_DIR}")
    add_library(nlohmann_json INTERFACE)
    target_include_directories(nlohmann_json INTERFACE "${PARKVILLE_VENDOR_DIR}")
    add_library(nlohmann_json::nlohmann_json ALIAS nlohmann_json)

    add_library(httplib STATIC "${PARKVILLE_VENDOR_DIR}/cpp-httplib/httplib.cpp")
    target_include_directories(httplib PUBLIC "${PARKVILLE_VENDOR_DIR}/cpp-httplib")
    if(WIN32)
        # CreateFile2 needs Windows 8+ declarations in the MinGW headers
        target_compile_definitions(httplib PUBLIC
            _WIN32_WINNT=0x0A00 WINVER=0x0A00)
    endif()
    find_package(Threads REQUIRED)
    target_link_libraries(httplib PUBLIC Threads::Threads)
    if(WIN32)
        target_link_libraries(httplib PUBLIC ws2_32)
    endif()
    add_library(httplib::httplib ALIAS httplib)
else()
    include(FetchContent)
    FetchContent_Declare(json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.11.3
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(json)
    FetchContent_Declare(httplib
        GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
        GIT_TAG v0.18.3
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(httplib)
endif()

# MySQL client: optional. On CentOS 7 build MariaDB Connector/C from source
# into $HOME/local and point MYSQLCLIENT_ROOT at it (see docs/BUILD.md).
option(PARKVILLE_WITH_MYSQL "Enable MySQL persistence" ON)
set(PARKVILLE_MYSQL_FOUND FALSE)
if(PARKVILLE_WITH_MYSQL)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(MYSQLCLIENT QUIET mysqlclient mariadb)
    endif()
    if(MYSQLCLIENT_FOUND)
        set(PARKVILLE_MYSQL_FOUND TRUE)
    else()
        find_path(MYSQLCLIENT_INCLUDE_DIR mysql.h
            PATHS "${MYSQLCLIENT_ROOT}/include" "${CMAKE_PREFIX_PATH}/include")
        find_library(MYSQLCLIENT_LIBRARY mysqlclient
            PATHS "${MYSQLCLIENT_ROOT}/lib" "${MYSQLCLIENT_ROOT}/lib64"
                  "${CMAKE_PREFIX_PATH}/lib" "${CMAKE_PREFIX_PATH}/lib64")
        if(MYSQLCLIENT_INCLUDE_DIR AND MYSQLCLIENT_LIBRARY)
            set(PARKVILLE_MYSQL_FOUND TRUE)
            set(MYSQLCLIENT_INCLUDE_DIRS "${MYSQLCLIENT_INCLUDE_DIR}")
            set(MYSQLCLIENT_LIBRARIES "${MYSQLCLIENT_LIBRARY}")
        endif()
    endif()
    if(NOT PARKVILLE_MYSQL_FOUND)
        message(STATUS "mysqlclient not found - building without MySQL persistence")
    endif()
endif()

add_library(parkville_core STATIC
    src/config.cpp
    src/util.cpp
    src/models.cpp
    src/leads.cpp
    src/repository.cpp
    src/memory_engine.cpp
    src/knowledge_base.cpp
    src/retriever.cpp
    src/knowledge_engine.cpp
    src/sales_engine.cpp
    src/llama_client.cpp
    src/decision.cpp
    src/perception.cpp
    src/reasoning.cpp
    src/personalization.cpp
    src/evaluation.cpp
    src/followup.cpp
    src/lead_capture.cpp
    src/token_budget.cpp
    src/response_generator.cpp
    src/orchestrator.cpp
    src/api.cpp
)
target_include_directories(parkville_core PUBLIC src PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(parkville_core PUBLIC nlohmann_json::nlohmann_json httplib::httplib)
target_compile_options(parkville_core PRIVATE -Wall -Wextra -Wno-unused-parameter)

if(PARKVILLE_MYSQL_FOUND)
    if(MYSQLCLIENT_FOUND)
        target_link_libraries(parkville_core PUBLIC ${MYSQLCLIENT_LIBRARIES})
        target_include_directories(parkville_core PRIVATE ${MYSQLCLIENT_INCLUDE_DIRS})
    else()
        target_link_libraries(parkville_core PUBLIC ${MYSQLCLIENT_LIBRARIES})
        target_include_directories(parkville_core PRIVATE ${MYSQLCLIENT_INCLUDE_DIRS})
    endif()
    target_compile_definitions(parkville_core PUBLIC PARKVILLE_HAS_MYSQL=1)
endif()

add_executable(parkville-agent src/main.cpp)
target_link_libraries(parkville-agent PRIVATE parkville_core)

install(TARGETS parkville-agent RUNTIME DESTINATION bin)
