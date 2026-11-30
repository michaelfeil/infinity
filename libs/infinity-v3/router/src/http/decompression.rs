//! Bounded request decompression applied before inference admission and parsing.
use async_compression::tokio::bufread::ZstdDecoder;
use axum::{
    body::Body,
    extract::{Request, State},
    http::{header, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use futures::StreamExt;
use std::{
    io,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
use tokio::io::{AsyncReadExt, BufReader};
use tokio_util::io::StreamReader;

const UNSUPPORTED: &str = "Expected request with `Content-Encoding: zstd`";
const COMPRESSED_LIMIT: &str = "Compressed request body exceeds the payload limit";
const DECOMPRESSED_LIMIT: &str = "Decompressed request body exceeds the payload limit";
const INVALID: &str = "Failed to decompress zstd request body";

pub(crate) async fn decompress_zstd(
    State(limit): State<usize>,
    request: Request,
    next: Next,
) -> Response {
    let Some(encoding) = request.headers().get(header::CONTENT_ENCODING) else {
        return next.run(request).await;
    };
    if encoding
        .to_str()
        .is_ok_and(|encoding| encoding.eq_ignore_ascii_case("identity"))
    {
        return next.run(request).await;
    }
    if !encoding
        .to_str()
        .is_ok_and(|encoding| encoding.eq_ignore_ascii_case("zstd"))
    {
        return (
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            [(header::ACCEPT_ENCODING, "zstd")],
            UNSUPPORTED,
        )
            .into_response();
    }

    let (mut parts, body) = request.into_parts();
    parts.headers.remove(header::CONTENT_ENCODING);
    parts.headers.remove(header::CONTENT_LENGTH);
    let compressed_limit_exceeded = Arc::new(AtomicBool::new(false));
    let exceeded = compressed_limit_exceeded.clone();
    let stream = body.into_data_stream().scan(0usize, move |total, chunk| {
        let result = match chunk {
            Ok(bytes) => match total.checked_add(bytes.len()) {
                Some(next) if next <= limit => {
                    *total = next;
                    Ok(bytes)
                }
                _ => {
                    exceeded.store(true, Ordering::Relaxed);
                    Err(io::Error::other(COMPRESSED_LIMIT))
                }
            },
            Err(error) => Err(io::Error::other(error)),
        };
        std::future::ready(Some(result))
    });
    let decoder = ZstdDecoder::new(BufReader::new(StreamReader::new(stream)));
    let mut decompressed = Vec::new();
    let read_limit = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    match decoder
        .take(read_limit)
        .read_to_end(&mut decompressed)
        .await
    {
        Ok(_) if decompressed.len() > limit => {
            (StatusCode::PAYLOAD_TOO_LARGE, DECOMPRESSED_LIMIT).into_response()
        }
        Ok(_) => {
            next.run(Request::from_parts(parts, Body::from(decompressed)))
                .await
        }
        Err(_) if compressed_limit_exceeded.load(Ordering::Relaxed) => {
            (StatusCode::PAYLOAD_TOO_LARGE, COMPRESSED_LIMIT).into_response()
        }
        Err(_) => (StatusCode::BAD_REQUEST, INVALID).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::response_format::Json;
    use axum::{body::to_bytes, routing::post, Router};
    use serde::{Deserialize, Serialize};
    use tower::ServiceExt;

    #[derive(Debug, Deserialize, PartialEq, Serialize)]
    struct Payload {
        value: String,
    }

    fn app(limit: usize) -> Router {
        Router::new()
            .route(
                "/echo",
                post(|Json(payload): Json<Payload>| async move { Json(payload) }),
            )
            .layer(axum::middleware::from_fn_with_state(limit, decompress_zstd))
    }

    fn request(content_type: &str, encoding: Option<&str>, body: Vec<u8>) -> Request {
        let mut builder = Request::builder()
            .method("POST")
            .uri("/echo")
            .header(header::CONTENT_TYPE, content_type);
        if let Some(encoding) = encoding {
            builder = builder.header(header::CONTENT_ENCODING, encoding);
        }
        builder.body(Body::from(body)).unwrap()
    }

    #[tokio::test]
    async fn decompresses_zstd_json_and_messagepack_requests() {
        let payload = Payload {
            value: "compressed message".into(),
        };
        for (content_type, encoded) in [
            ("application/json", serde_json::to_vec(&payload).unwrap()),
            (
                "application/msgpack",
                rmp_serde::to_vec_named(&payload).unwrap(),
            ),
        ] {
            let compressed = zstd::stream::encode_all(encoded.as_slice(), 0).unwrap();
            let response = app(1024)
                .oneshot(request(content_type, Some("zstd"), compressed))
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{content_type}");
            let body = to_bytes(response.into_body(), 1024).await.unwrap();
            assert_eq!(
                serde_json::from_slice::<Payload>(&body).unwrap(),
                payload,
                "{content_type}"
            );
        }
    }

    #[tokio::test]
    async fn rejects_invalid_and_oversized_compressed_requests() {
        let invalid = app(1024)
            .oneshot(request(
                "application/json",
                Some("zstd"),
                b"not zstd".to_vec(),
            ))
            .await
            .unwrap();
        assert_eq!(invalid.status(), StatusCode::BAD_REQUEST);
        let unsupported = app(1024)
            .oneshot(request(
                "application/json",
                Some("gzip"),
                b"ignored".to_vec(),
            ))
            .await
            .unwrap();
        assert_eq!(unsupported.status(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert_eq!(unsupported.headers()[header::ACCEPT_ENCODING], "zstd");
        let payload = serde_json::to_vec(&Payload {
            value: "x".repeat(2048),
        })
        .unwrap();
        let compressed = zstd::stream::encode_all(payload.as_slice(), 0).unwrap();
        let oversized = app(1024)
            .oneshot(request("application/json", Some("zstd"), compressed))
            .await
            .unwrap();
        assert_eq!(oversized.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }
}
