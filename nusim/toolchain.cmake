# NUSim build (cmake -DNUSIM=ON): native x86_64, with HTWK's libraries in /opt/htwk-deps as the NUSim image
# (NUSim mujoco/docker/teams/htwk/Dockerfile) builds them. Their CMake finds them through CMAKE_PREFIX_PATH, as in
# their own toolchain images.
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR x86_64)
set(CMAKE_C_COMPILER gcc)
set(CMAKE_CXX_COMPILER g++)
set(HTWK_DEPS /opt/htwk-deps CACHE PATH "HTWK's libraries")
set(CMAKE_PREFIX_PATH ${HTWK_DEPS})
# Installed (cmake --install) as on the robot: bin/ and its libraries in lib/
set(CMAKE_INSTALL_RPATH "\$ORIGIN/../lib" CACHE STRING "" FORCE)
