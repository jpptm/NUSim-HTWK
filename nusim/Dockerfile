# HTWK's K1 code built for x86_64 to play in NUSim: NUSim's ./b team install htwk builds this, with this fork as the
# context. Three stages: the libraries HTWK's own toolchain image has, the build, and what a player runs.

FROM ubuntu:24.04 AS deps
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake curl g++-11 git libopencv-dev libsimde-dev ninja-build pkg-config python3 \
    unzip \
    && rm -rf /var/lib/apt/lists/*
ENV PREFIX=/opt/htwk-deps
# Boost 1.89, the version HTWK builds with (its team messages serialise std::optional, which needs 1.84 on)
RUN curl -fL https://archives.boost.io/release/1.89.0/source/boost_1_89_0.tar.gz | tar -xz -C /tmp \
    && cd /tmp/boost_1_89_0 \
    && ./bootstrap.sh --with-libraries=filesystem,program_options,serialization,system --prefix=$PREFIX \
    && ./b2 -j$(nproc) link=shared threading=multi variant=release install >/dev/null \
    && rm -rf /tmp/boost_1_89_0
# loguru, with streams as HTWK builds it
RUN curl -fL https://github.com/emilk/loguru/archive/refs/tags/v2.1.0.tar.gz | tar -xz -C /tmp \
    && mkdir -p $PREFIX/include/loguru $PREFIX/lib \
    && cp /tmp/loguru-2.1.0/loguru.hpp $PREFIX/include/loguru/ \
    && g++ -O2 -fPIC -std=c++17 -DLOGURU_WITH_STREAMS=1 -c /tmp/loguru-2.1.0/loguru.cpp -o /tmp/loguru.o \
    && ar rcs $PREFIX/lib/libloguru.a /tmp/loguru.o && rm -rf /tmp/loguru*
# Booster's SDK 1.7.0, as B-Human's NUSim build uses. It carries its own FastDDS, so the FastCDR, FastRTPS and
# foonathan libraries HTWK links are empty stand-ins.
ARG BOOSTER_SDK=d5d8f7ae76d3e9f8cc224e682216f4681003ca46
RUN curl -fL https://github.com/BoosterRobotics/booster_robotics_sdk/archive/$BOOSTER_SDK.tar.gz | tar -xz -C /tmp \
    && cp -r /tmp/booster_robotics_sdk-$BOOSTER_SDK/include/. $PREFIX/include/ \
    && cp /tmp/booster_robotics_sdk-$BOOSTER_SDK/lib/x86_64/libbooster_robotics_sdk.a $PREFIX/lib/ \
    && mkdir -p $PREFIX/share/licenses/booster_robotics_sdk \
    && cp /tmp/booster_robotics_sdk-$BOOSTER_SDK/LICENSE $PREFIX/share/licenses/booster_robotics_sdk/ \
    && echo | gcc -shared -x c - -o $PREFIX/lib/libfastcdr.so \
    && echo | gcc -shared -x c - -o $PREFIX/lib/libfastrtps.so \
    && ar rc $PREFIX/lib/libfoonathan_memory-0.7.3.a \
    && rm -rf /tmp/booster_robotics_sdk-*
# ONNX Runtime 1.20.1 (CPU) for the firmware's walk and get-up policies (nusim/firmware), from Microsoft's NuGet
# package: its GitHub releases are gone
RUN curl -fL -o /tmp/ort.nupkg https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.20.1 \
    && mkdir -p $PREFIX/include/onnxruntime /tmp/ort && cd /tmp/ort && unzip -q /tmp/ort.nupkg \
    && cp build/native/include/*.h $PREFIX/include/onnxruntime/ \
    && cp runtimes/linux-x64/native/libonnxruntime.so $PREFIX/lib/ \
    && ln -s libonnxruntime.so $PREFIX/lib/libonnxruntime.so.1 \
    && mkdir -p $PREFIX/share/licenses/onnxruntime && cp LICENSE ThirdPartyNotices.txt $PREFIX/share/licenses/onnxruntime/ \
    && rm -rf /tmp/ort /tmp/ort.nupkg
# rerun's C++ SDK, which HTWK logs through (RERUN=off below: nothing is recorded), with the Arrow it builds
RUN curl -fL -o /tmp/rerun.zip https://github.com/rerun-io/rerun/releases/download/0.23.3/rerun_cpp_sdk.zip \
    && cd /tmp && unzip -q rerun.zip \
    && cmake -S /tmp/rerun_cpp_sdk -B /tmp/rerun-build -GNinja -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_INSTALL_PREFIX=$PREFIX -DRERUN_DOWNLOAD_AND_BUILD_ARROW=ON -DRERUN_ARROW_LINK_SHARED=OFF \
    && cmake --build /tmp/rerun-build && cmake --install /tmp/rerun-build \
    && ln -s librerun_c__linux_x64.a $PREFIX/lib/librerun_c.a \
    && rm -rf /tmp/rerun*
# TensorFlow Lite 2.10, as HTWK builds it, for its field border classifier: static, with XNNPACK, and with GCC 11
# as HTWK's toolchain has (TF 2.10 predates GCC 13)
RUN curl -fL https://github.com/tensorflow/tensorflow/archive/refs/tags/v2.10.0.tar.gz | tar -xz -C /tmp \
    && cmake -S /tmp/tensorflow-2.10.0/tensorflow/lite -B /tmp/tflite -GNinja -DCMAKE_BUILD_TYPE=Release \
       -DCMAKE_C_COMPILER=gcc-11 -DCMAKE_CXX_COMPILER=g++-11 \
       -DTFLITE_ENABLE_XNNPACK=ON -DTFLITE_ENABLE_GPU=OFF -DTFLITE_BUILD_SHARED_LIBS=OFF \
       -DTFLITE_KERNEL_TEST=OFF -DTFLITE_ENABLE_BENCHMARKS=OFF \
    && cmake --build /tmp/tflite --target tensorflow-lite \
    && mkdir -p $PREFIX/include/tensorflow \
    && cp -a /tmp/tensorflow-2.10.0/tensorflow/lite $PREFIX/include/tensorflow/ \
    && cd /tmp/tflite && cp -a libtensorflow-lite.a _deps/xnnpack-build/libXNNPACK.a pthreadpool/libpthreadpool.a \
       _deps/cpuinfo-build/libcpuinfo.a _deps/flatbuffers-build/libflatbuffers.a _deps/farmhash-build/libfarmhash.a \
       _deps/clog-build/libclog.a _deps/fft2d-build/libfft2d_fftsg*.a _deps/ruy-build/ruy/*.a \
       _deps/ruy-build/ruy/profiler/*.a $PREFIX/lib/ \
    && mkdir -p $PREFIX/share/licenses/tensorflow && cp /tmp/tensorflow-2.10.0/LICENSE $PREFIX/share/licenses/tensorflow/ \
    && rm -rf /tmp/tensorflow-2.10.0 /tmp/tflite

FROM deps AS build
COPY . /opt/htwk
# Installed as on the robot: the binary in bin/, its libraries in lib/, the firmware's policies in share/nusim
RUN cmake -S /opt/htwk -B /opt/htwk/build-nusim -GNinja -DNUSIM=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    && cmake --build /opt/htwk/build-nusim \
    && cmake --install /opt/htwk/build-nusim --prefix /opt/install \
    && cp -a $PREFIX/lib/libboost_*.so* /opt/install/lib/

FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopencv-calib3d406t64 libopencv-highgui406t64 libopencv-imgcodecs406t64 libopencv-imgproc406t64 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/install /opt/htwk
# What it reads from the robot's home: tactics, and the field border classifier
COPY --from=build /opt/htwk/deploy/tactics /home/booster/etc/tactics
COPY --from=build /opt/htwk/deploy/tflite /home/booster/etc/tflite
COPY --from=build /opt/htwk/LICENSE.md /opt/htwk/LICENSE.md
COPY --from=build /opt/htwk-deps/share/licenses /opt/htwk/licenses
COPY --from=build /opt/htwk/nusim/run.sh /opt/htwk/nusim/run.sh
# It writes its logs to the robot's home
RUN chmod -R a+rwX /home/booster
# Its rerun logging, off: nothing to view it with, and its recording grows without end
ENV RERUN=off
ENV HOME=/home/booster
# Takes its team and player from what ./b match gives it, then runs it (nusim/run.sh)
ENTRYPOINT ["/opt/htwk/nusim/run.sh"]
