find_package(OpenCV REQUIRED)

add_library(camera_nusim nusim_camera.cpp nusim_camera.h)
target_include_directories(camera_nusim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/.. ${OpenCV_INCLUDE_DIRS})
target_link_libraries(camera_nusim PUBLIC utils camera_pub_sub fluxlog ${OpenCV_LIBS} PRIVATE rt)
