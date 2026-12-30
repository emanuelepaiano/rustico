//! The dashboard's files (`web/`), embedded in the binary: plain HTML, CSS and ES modules, no
//! build step. `--ui-dir DIR` serves them from disk instead, so the UI can be edited and
//! reloaded without recompiling. The files are public; their API calls carry the user's key.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};

use crate::AppState;

macro_rules! assets {
    ($($name:literal),* $(,)?) => {
        /// (path under `/ui/`, contents)
        pub(crate) const ASSETS: &[(&str, &str)] = &[
            $(($name, include_str!(concat!("../../../web/", $name))),)*
        ];
    };
}

assets!(
    "index.html",
    "models.html",
    "style.css",
    "js/app.js",
    "js/util.js",
    "js/md.js",
    "js/dashboard.js",
    "js/slots.js",
    "js/logs.js",
    "js/playground.js",
    "js/requests.js",
    "js/config.js",
    "js/models.js",
);

fn mime(name: &str) -> &'static str {
    match name.rsplit('.').next() {
        Some("html") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("json") => "application/json",
        Some("svg") => "image/svg+xml",
        _ => "application/octet-stream",
    }
}

fn reply(name: &str, body: String) -> Response {
    let mut r = body.into_response();
    r.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(mime(name)));
    // Files change with the binary; the page is small, always revalidate.
    r.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    r
}

fn load(st: &AppState, name: &str) -> Option<String> {
    if name.contains("..") || name.starts_with('/') {
        return None;
    }
    if let Some(dir) = &st.ui_dir {
        return std::fs::read_to_string(dir.join(name)).ok();
    }
    ASSETS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, s)| s.to_string())
}

/// A file of the dashboard served without a model (the models page of `--config`).
pub(crate) fn asset_response(name: &str) -> Response {
    match ASSETS.iter().find(|(n, _)| *n == name) {
        Some((_, s)) => reply(name, s.to_string()),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

pub(crate) async fn index(State(st): State<Arc<AppState>>) -> Response {
    match load(&st, "index.html") {
        Some(s) => reply("index.html", s),
        None => (StatusCode::NOT_FOUND, "index.html not found").into_response(),
    }
}

pub(crate) async fn file(State(st): State<Arc<AppState>>, Path(name): Path<String>) -> Response {
    match load(&st, &name) {
        Some(s) => reply(&name, s),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_module_the_page_imports_is_embedded() {
        let have: Vec<&str> = ASSETS.iter().map(|(n, _)| *n).collect();
        for (name, src) in ASSETS {
            for part in src
                .split("from '")
                .skip(1)
                .chain(src.split("import('").skip(1))
            {
                let Some(path) = part.split('\'').next() else {
                    continue;
                };
                if let Some(rel) = path.strip_prefix("./") {
                    assert!(
                        have.contains(&format!("js/{rel}").as_str()),
                        "{name} imports {path}, which is not embedded"
                    );
                }
            }
        }
        assert!(ASSETS.iter().map(|(_, s)| s.len()).sum::<usize>() < 300 * 1024);
    }

    #[test]
    fn mime_types() {
        assert!(mime("js/app.js").starts_with("text/javascript"));
        assert!(mime("style.css").starts_with("text/css"));
    }
}
