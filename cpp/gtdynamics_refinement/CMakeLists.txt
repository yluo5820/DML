cmake_minimum_required(VERSION 3.16)
project(dml_gtdynamics_refinement LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(GTSAM CONFIG REQUIRED)
if(NOT GTDYNAMICS_SOURCE)
  message(FATAL_ERROR "GTDYNAMICS_SOURCE must name the pinned upstream source")
endif()
# Compile the actual upstream kinematic joint implementation, not a replacement
# model. SDF parsing and dynamics modules are unnecessary for supplied geometry.
add_library(gtdynamics_refinement_core STATIC
  ${GTDYNAMICS_SOURCE}/gtdynamics/universal_robot/Joint.cpp
  ${GTDYNAMICS_SOURCE}/gtdynamics/utils/DynamicsSymbol.cpp
  ${GTDYNAMICS_SOURCE}/gtdynamics/utils/values.cpp
  ${GTDYNAMICS_SOURCE}/gtdynamics/utils/utils.cpp)
target_include_directories(gtdynamics_refinement_core PUBLIC ${GTDYNAMICS_SOURCE})
target_link_libraries(gtdynamics_refinement_core PUBLIC gtsam)
set_target_properties(gtdynamics_refinement_core PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
add_executable(gtdynamics_refinement main.cpp)
target_link_libraries(gtdynamics_refinement PRIVATE gtdynamics_refinement_core)
set_target_properties(gtdynamics_refinement PROPERTIES NO_SYSTEM_FROM_IMPORTED ON)
if(APPLE)
  set_target_properties(gtdynamics_refinement PROPERTIES INSTALL_RPATH "@loader_path/../lib")
else()
  set_target_properties(gtdynamics_refinement PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
endif()
install(TARGETS gtdynamics_refinement RUNTIME DESTINATION bin)
