
cmake_minimum_required(VERSION 3.13)
set(PICO_BOARD pico2)
include($ENV{PICO_SDK_PATH}/external/pico_sdk_import.cmake)
project(crystal23_ringdown C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
pico_sdk_init()

add_executable(crystal23_ringdown ringdown_main.cpp)
pico_generate_pio_header(crystal23_ringdown ${CMAKE_CURRENT_LIST_DIR}/ringdown.pio)
target_link_libraries(crystal23_ringdown pico_stdlib hardware_pio hardware_adc hardware_dma)
pico_enable_stdio_usb(crystal23_ringdown 1)
pico_enable_stdio_uart(crystal23_ringdown 0)
pico_add_extra_outputs(crystal23_ringdown)

