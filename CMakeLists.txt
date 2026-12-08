cmake_minimum_required(VERSION 3.21)

project(coin_washer_classifier VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui ml)

add_library(coin_washer_lib STATIC
    src/circle_fit.cpp
    src/config.cpp
    src/detector.cpp
    src/evaluation.cpp
    src/features.cpp
    src/metrics.cpp
    src/pipeline.cpp
    src/svm_classifier.cpp
    src/visualization.cpp
)

target_include_directories(coin_washer_lib
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(coin_washer_lib
    PUBLIC
        ${OpenCV_LIBS}
)

target_compile_options(coin_washer_lib
    PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)

function(coin_washer_copy_runtime_dlls target_name)
    if(WIN32)
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                $<TARGET_RUNTIME_DLLS:${target_name}>
                $<TARGET_FILE_DIR:${target_name}>
            COMMAND_EXPAND_LISTS
        )
    endif()
endfunction()

add_executable(coin_washer_cli
    apps/detect_cli.cpp
)

target_link_libraries(coin_washer_cli
    PRIVATE
        coin_washer_lib
)

target_compile_options(coin_washer_cli
    PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)

coin_washer_copy_runtime_dlls(coin_washer_cli)

add_executable(coin_washer_label_cli
    apps/label_cli.cpp
)

target_link_libraries(coin_washer_label_cli
    PRIVATE
        coin_washer_lib
)

target_compile_options(coin_washer_label_cli
    PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)

coin_washer_copy_runtime_dlls(coin_washer_label_cli)

add_executable(coin_washer_eval_cli
    apps/eval_cli.cpp
)

target_link_libraries(coin_washer_eval_cli
    PRIVATE
        coin_washer_lib
)

target_compile_options(coin_washer_eval_cli
    PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)

coin_washer_copy_runtime_dlls(coin_washer_eval_cli)

add_executable(coin_washer_train_svm_cli
    apps/train_svm_cli.cpp
)

target_link_libraries(coin_washer_train_svm_cli
    PRIVATE
        coin_washer_lib
)

target_compile_options(coin_washer_train_svm_cli
    PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)

coin_washer_copy_runtime_dlls(coin_washer_train_svm_cli)

add_executable(coin_washer_stress_cli
    apps/stress_cli.cpp
)

target_link_libraries(coin_washer_stress_cli
    PRIVATE
        coin_washer_lib
)

target_compile_options(coin_washer_stress_cli
    PRIVATE
        $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8>
        $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
)

coin_washer_copy_runtime_dlls(coin_washer_stress_cli)

include(CTest)
if(BUILD_TESTING)
    add_executable(coin_washer_tests
        tests/test_smoke.cpp
    )

    target_link_libraries(coin_washer_tests
        PRIVATE
            coin_washer_lib
    )

    target_compile_definitions(coin_washer_tests
        PRIVATE
            COIN_WASHER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )

    target_compile_options(coin_washer_tests
        PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
    )

    coin_washer_copy_runtime_dlls(coin_washer_tests)

    add_test(NAME coin_washer_tests COMMAND coin_washer_tests)

    add_executable(coin_washer_eval_tests
        tests/test_evaluation.cpp
    )

    target_link_libraries(coin_washer_eval_tests
        PRIVATE
            coin_washer_lib
    )

    target_compile_definitions(coin_washer_eval_tests
        PRIVATE
            COIN_WASHER_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )

    target_compile_options(coin_washer_eval_tests
        PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
    )

    coin_washer_copy_runtime_dlls(coin_washer_eval_tests)

    add_test(NAME coin_washer_eval_tests COMMAND coin_washer_eval_tests)

    add_executable(coin_washer_component_tests
        tests/test_pipeline_components.cpp
    )

    target_link_libraries(coin_washer_component_tests
        PRIVATE
            coin_washer_lib
    )

    target_compile_options(coin_washer_component_tests
        PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
    )

    coin_washer_copy_runtime_dlls(coin_washer_component_tests)

    add_test(NAME coin_washer_component_tests COMMAND coin_washer_component_tests)

    add_executable(coin_washer_contour_svm_tests
        tests/test_contour_svm.cpp
    )

    target_link_libraries(coin_washer_contour_svm_tests
        PRIVATE
            coin_washer_lib
    )

    target_compile_options(coin_washer_contour_svm_tests
        PRIVATE
            $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8>
            $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-Wall -Wextra -Wpedantic>
    )

    coin_washer_copy_runtime_dlls(coin_washer_contour_svm_tests)

    add_test(NAME coin_washer_contour_svm_tests COMMAND coin_washer_contour_svm_tests)
endif()
