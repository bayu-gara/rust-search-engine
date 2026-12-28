FROM rust:1.100.1-slim-bookworm@sha256:47145dcd375f5f2a29b245a79009b5a341c6001cf42e9bff5f5e5ab9f4abf16a AS builder
WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY stage1/assets.json stage1/bundle.json ./stage1/
COPY src ./src
RUN cargo build --locked --release

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /build/target/release/rust-search-engine /usr/local/bin/
COPY stage1/bundle.json ./stage1/
USER 65532:65532
ENTRYPOINT ["rust-search-engine"]
CMD ["--help"]
