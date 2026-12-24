# syntax=docker/dockerfile:1
#
# safefilter development image.
#
#   toolchain : Ubuntu 24.04 (Python 3.12) + acados (pinned) + acados_template
#   dev       : toolchain + safefilter[dev,bench] installed editable at /ws/safefilter
#
# Build:  make docker-build            (core, BASE=ubuntu:24.04)
#         make docker-build-ros        (BASE=ros:jazzy-ros-base, used from M11 on)
# Run:    make shell / make verify     (repo is bind-mounted at /ws/safefilter)

ARG BASE=ubuntu:24.04

FROM ${BASE} AS toolchain

ARG ACADOS_REF=v0.6.1
ENV DEBIAN_FRONTEND=noninteractive \
    ACADOS_SOURCE_DIR=/opt/acados \
    LD_LIBRARY_PATH=/opt/acados/lib \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    UV_LINK_MODE=copy

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates curl \
        python3 python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch ${ACADOS_REF} https://github.com/acados/acados.git ${ACADOS_SOURCE_DIR} \
    && cd ${ACADOS_SOURCE_DIR} \
    && git submodule update --init --recursive --depth 1 \
    && mkdir -p build && cd build \
    && cmake -DACADOS_WITH_QPOASES=ON .. \
    && make install -j"$(nproc)" \
    && rm -rf ${ACADOS_SOURCE_DIR}/build

# --system-site-packages lets the venv see rclpy when BASE is a ROS image.
RUN python3 -m venv --system-site-packages ${VIRTUAL_ENV} \
    && ${VIRTUAL_ENV}/bin/pip install --no-cache-dir uv \
    && uv pip install --no-cache -e ${ACADOS_SOURCE_DIR}/interfaces/acados_template

# M0 smoke test: also downloads the t_renderer binary into ${ACADOS_SOURCE_DIR}/bin
# so code generation works offline at runtime.
RUN cd ${ACADOS_SOURCE_DIR}/examples/acados_python/getting_started \
    && python minimal_example_ocp.py \
    && rm -rf c_generated_code *.json

FROM toolchain AS dev

ARG BASE
# Use the project venv for colcon's setuptools and pytest subprocesses.
RUN if [ "${BASE}" = "ros:jazzy-ros-base" ]; then \
        apt-get update && apt-get install -y --no-install-recommends \
            python3-colcon-common-extensions python3-setuptools \
            ros-jazzy-launch-testing ros-jazzy-nav2-msgs \
            ros-jazzy-tf2-ros-py ros-jazzy-visualization-msgs \
        && rm -rf /var/lib/apt/lists/* \
        && printf '%s\n' '#!/bin/sh' 'exec /opt/venv/bin/python /usr/bin/colcon "$@"' \
            > /usr/local/bin/colcon \
        && chmod +x /usr/local/bin/colcon \
        && printf '%s\n' '. /opt/ros/jazzy/setup.sh' > /etc/profile.d/safefilter-ros.sh; \
    fi

WORKDIR /ws/safefilter
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# Racing benchmarks need Gymnasium, but pure pursuit does not need the SAC stack.
RUN uv pip install --no-cache -e ".[dev,bench]" 'gymnasium>=1.0'

# Run as non-root. The Makefile passes --user $(id -u):$(id -g) so files written to the
# bind mount stay owned by the caller (uid 1000 locally, 1001 on GitHub runners). The venv
# and /opt/acados stay root-owned and read-only: change dependencies by editing
# pyproject.toml and rebuilding (make docker-build), not with pip inside the container.
USER 1000
ENV HOME=/tmp/home
RUN mkdir -p ${HOME} && chmod 1777 ${HOME}

CMD ["bash"]

FROM dev AS ros-sim

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-nav2-bringup ros-jazzy-nav2-minimal-tb3-sim \
        ros-jazzy-rosbag2 ros-jazzy-rosbag2-storage-mcap \
    && rm -rf /var/lib/apt/lists/*

COPY --chown=1000:1000 ros2_ws/src ./ros2_ws/src
WORKDIR /ws/safefilter/ros2_ws
USER 1000
RUN . /opt/ros/jazzy/setup.sh \
    && colcon build --packages-select safefilter_ros
# setup.py installs the reusable node launch; this launch drives the container trial.
COPY ros2_ws/src/safefilter_ros/launch/tb3_trial.launch.py \
    ./install/safefilter_ros/share/safefilter_ros/launch/

WORKDIR /tmp/home
