# An ARM64 image that runs the pinned x86-64 Rattle toolchain under QEMU.
# Rosetta, Docker Desktop's default emulator, crashes it at startup.
FROM --platform=linux/amd64 ghcr.io/nwnuyhs/rattle@sha256:311298f7b81fefd0b96c1842b34e4d186b3b70daa3c72e475b139d0c92022126 AS rattle
FROM --platform=linux/arm64 debian:trixie-slim
RUN apt-get update && apt-get install -y --no-install-recommends qemu-user && rm -rf /var/lib/apt/lists/*
COPY --from=rattle /opt/rattle /opt/rattle
RUN echo "f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0  /opt/rattle/bin/rattle" | sha256sum -c -
ENV QEMU_CPU=max
# rattle-run and the programs it makes go through QEMU too.
RUN mv /opt/rattle/bin/rattle /opt/rattle/bin/rattle.x86 \
    && printf '#!/bin/sh\nexec qemu-x86_64 /opt/rattle/bin/rattle.x86 "$@"\n' > /opt/rattle/bin/rattle && chmod +x /opt/rattle/bin/rattle
ENV RATTLE_HOME=/opt/rattle PATH=/opt/rattle/bin:/usr/local/bin:/usr/bin:/bin
WORKDIR /src
