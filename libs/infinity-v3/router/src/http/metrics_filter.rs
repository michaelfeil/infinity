//! `name[]` filtering for `/metrics`, following the Prometheus client convention
//! (client_golang's promhttp): `?name[]=a&name[]=b` returns only those metric families.

const SAMPLE_SUFFIXES: [&str; 5] = ["_bucket", "_sum", "_count", "_total", "_created"];

/// Values of every `name[]` parameter in a raw query string, in order.
pub(crate) fn requested_names(query: &str) -> Vec<String> {
    query
        .split('&')
        .filter_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            if percent_decode(key)? != "name[]" {
                return None;
            }
            percent_decode(value).filter(|name| !name.is_empty())
        })
        .collect()
}

/// Keeps the HELP/TYPE lines and samples of the requested families from a text exposition.
pub(crate) fn filter_families(rendered: &str, names: &[String]) -> String {
    let wanted = |family: &str| names.iter().any(|name| name == family);
    let mut out = String::new();
    let mut current: Option<&str> = None;
    for line in rendered.lines() {
        let keep = if let Some(comment) = line.strip_prefix('#') {
            let mut parts = comment.split_whitespace();
            match (parts.next(), parts.next()) {
                (Some("HELP" | "TYPE"), Some(family)) => {
                    current = Some(family);
                    wanted(family)
                }
                _ => false,
            }
        } else if line.trim().is_empty() {
            false
        } else {
            let sample = sample_name(line);
            let family = match current {
                Some(family) if belongs_to(sample, family) => family,
                _ => base_name(sample),
            };
            wanted(family)
        };
        if keep {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn sample_name(line: &str) -> &str {
    line.split(['{', ' ', '\t']).next().unwrap_or(line)
}

fn belongs_to(sample: &str, family: &str) -> bool {
    sample == family
        || SAMPLE_SUFFIXES
            .iter()
            .any(|suffix| sample.strip_suffix(suffix) == Some(family))
}

fn base_name(sample: &str) -> &str {
    SAMPLE_SUFFIXES
        .iter()
        .find_map(|suffix| sample.strip_suffix(suffix))
        .unwrap_or(sample)
}

fn percent_decode(input: &str) -> Option<String> {
    let mut out = Vec::with_capacity(input.len());
    let mut bytes = input.bytes();
    while let Some(byte) = bytes.next() {
        match byte {
            b'+' => out.push(b' '),
            b'%' => {
                let high = char::from(bytes.next()?).to_digit(16)?;
                let low = char::from(bytes.next()?).to_digit(16)?;
                out.push(u8::try_from(high * 16 + low).ok()?);
            }
            other => out.push(other),
        }
    }
    String::from_utf8(out).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const RENDERED: &str = "\
# HELP te_request_input_length Input Length
# TYPE te_request_input_length histogram
te_request_input_length_bucket{le=\"10\"} 3
te_request_input_length_bucket{le=\"+Inf\"} 5
te_request_input_length_sum 120
te_request_input_length_count 5

# TYPE te_request_count counter
te_request_count{method=\"single\"} 7

# TYPE te_queue_size gauge
te_queue_size 2

# TYPE foo counter
foo 1

# TYPE foo_count gauge
foo_count 9
";

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|name| name.to_string()).collect()
    }

    #[test]
    fn keeps_every_line_of_a_histogram_family() {
        let filtered = filter_families(RENDERED, &names(&["te_request_input_length"]));
        assert_eq!(
            filtered,
            "\
# HELP te_request_input_length Input Length
# TYPE te_request_input_length histogram
te_request_input_length_bucket{le=\"10\"} 3
te_request_input_length_bucket{le=\"+Inf\"} 5
te_request_input_length_sum 120
te_request_input_length_count 5
"
        );
    }

    #[test]
    fn keeps_several_families() {
        let filtered = filter_families(RENDERED, &names(&["te_request_count", "te_queue_size"]));
        assert_eq!(
            filtered,
            "\
# TYPE te_request_count counter
te_request_count{method=\"single\"} 7
# TYPE te_queue_size gauge
te_queue_size 2
"
        );
    }

    #[test]
    fn unknown_name_returns_nothing() {
        assert_eq!(filter_families(RENDERED, &names(&["missing"])), "");
    }

    #[test]
    fn a_family_named_like_another_familys_suffix_stays_separate() {
        assert_eq!(
            filter_families(RENDERED, &names(&["foo"])),
            "# TYPE foo counter\nfoo 1\n"
        );
        assert_eq!(
            filter_families(RENDERED, &names(&["foo_count"])),
            "# TYPE foo_count gauge\nfoo_count 9\n"
        );
    }

    #[test]
    fn samples_without_type_lines_match_by_base_name() {
        let rendered = "x_sum 1\nx_count 2\ny 3\n";
        assert_eq!(
            filter_families(rendered, &names(&["x"])),
            "x_sum 1\nx_count 2\n"
        );
    }

    #[test]
    fn parses_repeated_and_encoded_name_parameters() {
        assert_eq!(
            requested_names("name[]=a&name%5B%5D=b&other=c&name[]="),
            names(&["a", "b"])
        );
        assert_eq!(
            requested_names("name[]=te%5Fqueue%5Fsize"),
            names(&["te_queue_size"])
        );
        assert!(requested_names("").is_empty());
        assert!(requested_names("name=a").is_empty());
    }

    #[test]
    fn rejects_malformed_percent_encoding() {
        assert!(requested_names("name[]=%zz").is_empty());
        assert!(requested_names("name[]=%4").is_empty());
    }
}
