# The Booster firmware's motion for the NUSim build (firmware.h): walk and get-up policies on ONNX Runtime
find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h PATHS ${CMAKE_PREFIX_PATH}/include/onnxruntime REQUIRED NO_DEFAULT_PATH)
find_library(ORT_LIBRARY onnxruntime PATHS ${CMAKE_PREFIX_PATH}/lib REQUIRED NO_DEFAULT_PATH)

add_library(nusim_firmware firmware.cpp firmware.h onnx_policy.cpp onnx_policy.h)
target_include_directories(nusim_firmware PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${ORT_INCLUDE_DIR})
target_link_libraries(nusim_firmware PUBLIC booster_robotics_sdk sensor_pub_sub utils time loguru PRIVATE ${ORT_LIBRARY})
target_compile_features(nusim_firmware PUBLIC cxx_std_20)

install(FILES models/k1_walk.onnx models/k1_getup.onnx DESTINATION share/nusim)
install(FILES ${ORT_LIBRARY} ${ORT_LIBRARY}.1 DESTINATION lib)
