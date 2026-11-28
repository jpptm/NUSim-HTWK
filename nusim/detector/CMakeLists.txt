# The NUSim build's detector: the simulator's ground truth, seen through the head camera
find_package(OpenCV REQUIRED)

add_library(trt_detect
  nusim_detector.h
  nusim_detector.cpp
  ${CMAKE_SOURCE_DIR}/nusim/ground_truth/WorldSnapshot.cxx
  ${CMAKE_SOURCE_DIR}/nusim/ground_truth/WorldSnapshotPubSubTypes.cxx
  ${CMAKE_SOURCE_DIR}/nusim/ground_truth/WorldSnapshotCdrAux.ipp
)
# The .ipp holds the serialisers' template specialisations: a source of its own
set_source_files_properties(${CMAKE_SOURCE_DIR}/nusim/ground_truth/WorldSnapshotCdrAux.ipp
  PROPERTIES LANGUAGE CXX HEADER_FILE_ONLY OFF)
target_include_directories(trt_detect PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/vision/booster_vision ${OpenCV_INCLUDE_DIRS}
  PRIVATE ${CMAKE_SOURCE_DIR}/nusim/ground_truth)
target_link_libraries(trt_detect PUBLIC booster_robotics_sdk SoccerField loguru ${OpenCV_LIBS})
target_compile_features(trt_detect PUBLIC cxx_std_20)
