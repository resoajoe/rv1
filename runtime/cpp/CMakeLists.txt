cmake_minimum_required(VERSION 3.16)
project(rv1_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

option(RV1_USE_LIBOQS "Link liboqs instead of OpenSSL 3.5+ EVP for ML-KEM-768/ML-DSA-65" OFF)

if(EMSCRIPTEN)
    set(RV1_USE_LIBOQS ON)
    add_executable(rv1_crypto rv1_core_native.cpp)
    target_compile_definitions(rv1_crypto PRIVATE RV1_USE_LIBOQS=1)
    target_link_libraries(rv1_crypto PRIVATE oqs)
    set_target_properties(rv1_crypto PROPERTIES
        SUFFIX ".js"
        LINK_FLAGS "-s WASM=1 -s EXPORTED_FUNCTIONS='[\"_rv1_init_tables\",\"_rv1_rans_encode_gaussian\",\"_rv1_rans_decode_gaussian\",\"_rv1_rans_encode_sparse\",\"_rv1_rans_decode_sparse\",\"_rv1_mlkem768_keygen\",\"_rv1_mlkem768_encaps\",\"_rv1_mlkem768_decaps\",\"_rv1_mldsa65_keygen\",\"_rv1_mldsa65_sign\",\"_rv1_mldsa65_verify\"]' -s ALLOW_MEMORY_GROWTH=1"
    )
else()
    add_library(rv1_native SHARED rv1_core_native.cpp)
    if(RV1_USE_LIBOQS)
        target_compile_definitions(rv1_native PRIVATE RV1_USE_LIBOQS=1)
        target_link_libraries(rv1_native PRIVATE oqs)
    else()
        find_package(OpenSSL 3.5 REQUIRED)
        target_link_libraries(rv1_native PRIVATE OpenSSL::Crypto)
    endif()
endif()
