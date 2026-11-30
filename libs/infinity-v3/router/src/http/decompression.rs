//! Bounded zstd request decompression applied before inference admission and parsing.
use axum::{
    body::{to_bytes, Body},
    extract::{Request, State},
    http::{header, Method, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
};
use std::io::Read;
use zstd::stream::read::Decoder;

const UNSUPPORTED: &str = "Expected request with `Content-Encoding: zstd`";
const COMPRESSED_LIMIT: &str = "Compressed request body exceeds the payload limit";
const DECOMPRESSED_LIMIT: &str = "Decompressed request body exceeds the payload limit";
const INVALID: &str = "Failed to decompress zstd request body";

pub(crate) async fn decompress_zstd(
    State(limit): State<usize>,
    request: Request,
    next: Next,
) -> Response {
    if request.method() != Method::POST {
        return next.run(request).await;
    }
    let Some(encoding) = request.headers().get(header::CONTENT_ENCODING) else {
        return next.run(request).await;
    };
    match encoding.to_str() {
        Ok(encoding) if encoding.eq_ignore_ascii_case("identity") => {
            return next.run(request).await;
        }
        Ok(encoding) if encoding.eq_ignore_ascii_case("zstd") => {}
        _ => {
            return (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                [(header::ACCEPT_ENCODING, "zstd")],
                UNSUPPORTED,
            )
                .into_response();
        }
    }

    let (mut parts, body) = request.into_parts();
    parts.headers.remove(header::CONTENT_ENCODING);
    parts.headers.remove(header::CONTENT_LENGTH);
    let Ok(compressed) = to_bytes(body, limit).await else {
        return (StatusCode::PAYLOAD_TOO_LARGE, COMPRESSED_LIMIT).into_response();
    };
    let read_limit = u64::try_from(limit).unwrap_or(u64::MAX).saturating_add(1);
    let decompressed = match tokio::task::spawn_blocking(move || {
        let decoder = Decoder::new(compressed.as_ref())?;
        let mut output = Vec::new();
        decoder.take(read_limit).read_to_end(&mut output)?;
        Ok::<_, std::io::Error>(output)
    })
    .await
    {
        Ok(Ok(output)) => output,
        _ => return (StatusCode::BAD_REQUEST, INVALID).into_response(),
    };
    if decompressed.len() > limit {
        return (StatusCode::PAYLOAD_TOO_LARGE, DECOMPRESSED_LIMIT).into_response();
    }
    next.run(Request::from_parts(parts, Body::from(decompressed)))
        .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::response_format::Json;
    use axum::{routing::post, Router};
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
    async fn decompresses_zstd_json_requests() {
        let payload = Payload {
            value: "compressed message".into(),
        };
        let encoded = serde_json::to_vec(&payload).unwrap();
        let compressed = zstd::stream::encode_all(encoded.as_slice(), 0).unwrap();
        let response = app(1024)
            .oneshot(request("application/json", Some("zstd"), compressed))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(serde_json::from_slice::<Payload>(&body).unwrap(), payload);
    }

    #[tokio::test]
    async fn decodes_concatenated_zstd_frames() {
        let payload = Payload {
            value: "split across frames".into(),
        };
        let encoded = serde_json::to_vec(&payload).unwrap();
        let split = encoded.len() / 2;
        let mut compressed = zstd::stream::encode_all(&encoded[..split], 0).unwrap();
        compressed.extend(zstd::stream::encode_all(&encoded[split..], 0).unwrap());
        let response = app(1024)
            .oneshot(request("application/json", Some("zstd"), compressed))
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(serde_json::from_slice::<Payload>(&body).unwrap(), payload);
    }

    #[tokio::test]
    async fn skips_decompression_for_non_post_requests() {
        let app = Router::new()
            .route("/info", axum::routing::get(|| async { "ok" }))
            .layer(axum::middleware::from_fn_with_state(8, decompress_zstd));
        let request = Request::builder()
            .method(Method::GET)
            .uri("/info")
            .header(header::CONTENT_ENCODING, "zstd")
            .body(Body::from("not zstd"))
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(to_bytes(response.into_body(), 1024).await.unwrap(), "ok");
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
