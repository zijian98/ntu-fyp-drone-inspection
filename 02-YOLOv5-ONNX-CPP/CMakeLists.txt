cmake_minimum_required(VERSION 3.0)

project(ONNX_Detector)
find_package(OpenCV REQUIRED)

# Create the executable
add_executable(onnx_crack src/onnx.cpp)

# Link the OpenCV libraries to the executable
target_link_libraries(onnx_crack ${OpenCV_LIBS})
