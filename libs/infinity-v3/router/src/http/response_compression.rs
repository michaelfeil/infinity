use axum::body::HttpBody;
use axum::http::{header, Response};
use axum::Router;
use tower_http::compression::{CompressionLayer, CompressionLevel, Predicate};

const DISABLE_RESPONSE_COMPRESSION: &str =
    infinity_v3_config::infinity_env!("DISABLE_RESPONSE_COMPRESSION");
const MIN_RESPONSE_BYTES: u64 = 96 * 1024;

pub(super) fn apply(router: Router) -> Router {
    let disable = std::env::var(DISABLE_RESPONSE_COMPRESSION);
    let enabled = !matches!(disable.as_deref(), Ok("1" | "true"));
    apply_if_enabled(router, enabled)
}

fn apply_if_enabled(router: Router, enabled: bool) -> Router {
    if !enabled {
        return router;
    }

    router.layer(
        CompressionLayer::new()
            .no_gzip()
            .no_deflate()
            .no_br()
            .zstd(true)
            .quality(CompressionLevel::Precise(1))
            .compress_when(LargeResponse),
    )
}

#[derive(Clone, Copy)]
struct LargeResponse;

impl Predicate for LargeResponse {
    fn should_compress<B: HttpBody>(&self, response: &Response<B>) -> bool {
        let size = response.body().size_hint();
        size.exact()
            .or_else(|| {
                response
                    .headers()
                    .get(header::CONTENT_LENGTH)
                    .and_then(|value| value.to_str().ok())
                    .and_then(|value| value.parse().ok())
            })
            // Streamed responses without a known size stay unbuffered.
            .unwrap_or_else(|| size.lower())
            >= MIN_RESPONSE_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body, Bytes};
    use axum::extract::{Path, Request};
    use axum::routing::get;
    use tower::ServiceExt;

    fn body(size: usize) -> Bytes {
        Bytes::from(vec![b'a'; size])
    }

    #[tokio::test]
    async fn compresses_only_large_responses_with_positive_zstd_acceptance() {
        let app =
            apply_if_enabled(
                Router::new().route(
                    "/:size",
                    get(|Path(size): Path<usize>| async move {
                        ([(header::VARY, "Accept")], body(size))
                    }),
                ),
                true,
            );

        for (size, accept, compressed) in [
            (MIN_RESPONSE_BYTES - 1, Some("zstd"), false),
            (MIN_RESPONSE_BYTES, Some("zstd"), true),
            (MIN_RESPONSE_BYTES + 1, Some("gzip, zstd;q=0.5"), true),
            (MIN_RESPONSE_BYTES, Some("zstd;q=0"), false),
            (MIN_RESPONSE_BYTES, Some("gzip, br, *"), false),
            (MIN_RESPONSE_BYTES, None, false),
        ] {
            let mut request = Request::builder().uri(format!("/{size}"));
            if let Some(accept) = accept {
                request = request.header(header::ACCEPT_ENCODING, accept);
            }
            let response = app
                .clone()
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            let headers = response.headers();
            assert_eq!(
                headers
                    .get(header::CONTENT_ENCODING)
                    .and_then(|v| v.to_str().ok()),
                compressed.then_some("zstd"),
                "{size} bytes with {accept:?}",
            );
            let vary = headers.get_all(header::VARY);
            assert!(vary.iter().any(|v| v == "Accept"));
            assert_eq!(
                vary.iter()
                    .any(|v| v.as_bytes().eq_ignore_ascii_case(b"accept-encoding")),
                size >= MIN_RESPONSE_BYTES,
            );
            let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            let expected = body(size as usize);
            if compressed {
                assert_eq!(zstd::stream::decode_all(bytes.as_ref()).unwrap(), expected);
            } else {
                assert_eq!(bytes, expected);
            }
        }
    }

    #[tokio::test]
    async fn boot_opt_out_and_unknown_sizes_leave_responses_uncompressed() {
        let router = || {
            Router::new()
                .route(
                    "/known",
                    get(|| async { body(MIN_RESPONSE_BYTES as usize) }),
                )
                .route(
                    "/unknown",
                    get(|| async {
                        Body::from_stream(futures::stream::once(async {
                            Ok::<_, std::convert::Infallible>(body(MIN_RESPONSE_BYTES as usize))
                        }))
                    }),
                )
        };

        for (enabled, path) in [(false, "/known"), (true, "/unknown")] {
            let response = apply_if_enabled(router(), enabled)
                .oneshot(
                    Request::builder()
                        .uri(path)
                        .header(header::ACCEPT_ENCODING, "zstd")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert!(!response.headers().contains_key(header::CONTENT_ENCODING));
            assert_eq!(
                to_bytes(response.into_body(), usize::MAX).await.unwrap(),
                body(MIN_RESPONSE_BYTES as usize),
            );
        }
    }
}
