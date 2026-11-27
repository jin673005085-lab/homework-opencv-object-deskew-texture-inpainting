cmake_minimum_required(VERSION 3.16)
project(rotate_object LANGUAGES CXX)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs photo highgui
             HINTS "${CMAKE_CURRENT_SOURCE_DIR}/opencv-install")
add_executable(rotate_object main.cpp)
target_compile_features(rotate_object PRIVATE cxx_std_17)
target_link_libraries(rotate_object PRIVATE ${OpenCV_LIBS})

enable_testing()
add_test(NAME synthetic_images COMMAND rotate_object --self-test)
