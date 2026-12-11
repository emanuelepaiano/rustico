use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::extract::State;
use axum::http::{Request, StatusCode};
use axum::routing::{get, post};
use http_body_util::BodyExt;
use tower::ServiceExt;

use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Ok,
    Fail503,
    Busy429,
    Stream,
}

struct Mock {
    port: u16,
    hits: Arc<AtomicUsize>,
    mode: Arc<Mutex<Mode>>,
}

/// An OpenAI-looking engine on a free port: serves `models`, answers completions according to
/// its mode and echoes what it received (model name, API key).
async fn mock(name: &'static str, models: &[&str], mode: Mode) -> Mock {
    #[derive(Clone)]
    struct M {
        name: &'static str,
        models: Vec<String>,
        hits: Arc<AtomicUsize>,
        mode: Arc<Mutex<Mode>>,
    }
    let m = M {
        name,
        models: models.iter().map(|s| s.to_string()).collect(),
        hits: Arc::new(AtomicUsize::new(0)),
        mode: Arc::new(Mutex::new(mode)),
    };
    let out = (m.hits.clone(), m.mode.clone());
    async fn chat(State(m): State<M>, headers: HeaderMap, body: Bytes) -> Response {
        m.hits.fetch_add(1, Ordering::SeqCst);
        let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
        let mode = *m.mode.lock().unwrap();
        match mode {
            Mode::Fail503 => StatusCode::SERVICE_UNAVAILABLE.into_response(),
            Mode::Busy429 => StatusCode::TOO_MANY_REQUESTS.into_response(),
            Mode::Ok => axum::Json(json!({
                "upstream": m.name, "model": v["model"],
                "auth": headers.get("authorization").and_then(|a| a.to_str().ok()),
            }))
            .into_response(),
            Mode::Stream => {
                let (tx, rx) =
                    tokio::sync::mpsc::unbounded_channel::<Result<Bytes, std::io::Error>>();
                tokio::spawn(async move {
                    for i in 0..3 {
                        let _ = tx.send(Ok(Bytes::from(format!("data: chunk{i}\n\n"))));
                        tokio::time::sleep(Duration::from_millis(120)).await;
                    }
                    let _ = tx.send(Ok(Bytes::from("data: [DONE]\n\n")));
                });
                (
                    [(header::CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(tokio_stream::wrappers::UnboundedReceiverStream::new(rx)),
                )
                    .into_response()
            }
        }
    }
    let app = axum::Router::new()
        .route(
            "/v1/models",
            get(|State(m): State<M>| async move {
                axum::Json(
                    json!({"data": m.models.iter().map(|i| json!({"id": i})).collect::<Vec<_>>()}),
                )
            }),
        )
        .route("/v1/chat/completions", post(chat))
        .with_state(m);
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    Mock {
        port,
        hits: out.0,
        mode: out.1,
    }
}

fn up(name: &str, port: u16) -> String {
    format!("[[upstream]]\nname = \"{name}\"\nurl = \"http://127.0.0.1:{port}\"\n")
}

fn router(toml: &str) -> Arc<Router> {
    Arc::new(Router::new(RouterConfig::parse(toml).unwrap(), None))
}

async fn ask(app: &axum::Router, model: &str) -> (StatusCode, Option<String>, Value) {
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("authorization", "Bearer client-key")
        .body(Body::from(
            json!({"model": model, "messages": []}).to_string(),
        ))
        .unwrap();
    let res = app.clone().oneshot(req).await.unwrap();
    let status = res.status();
    let up = res
        .headers()
        .get("x-rustico-upstream")
        .map(|v| v.to_str().unwrap().to_string());
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        up,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn routes_by_the_models_the_upstreams_report() {
    let (a, b) = (
        mock("a", &["alpha"], Mode::Ok).await,
        mock("b", &["beta"], Mode::Ok).await,
    );
    let r = router(&(up("a", a.port) + &up("b", b.port)));
    r.probe_all().await;
    let app = standalone(r.clone(), None);
    let (s, who, v) = ask(&app, "alpha").await;
    assert_eq!(
        (s, who.as_deref(), v["upstream"].as_str()),
        (StatusCode::OK, Some("a"), Some("a"))
    );
    let (_, who, _) = ask(&app, "beta").await;
    assert_eq!(who.as_deref(), Some("b"));
    let (s, _, v) = ask(&app, "gamma").await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{v}");
}

#[tokio::test]
async fn falls_back_on_503_429_and_refused_connections_without_the_client_noticing() {
    let bad = mock("bad", &["m"], Mode::Fail503).await;
    let busy = mock("busy", &["m"], Mode::Busy429).await;
    let good = mock("good", &["m"], Mode::Ok).await;
    // A port nobody listens on.
    let dead = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let cfg = format!(
        "[settings]\nretries = 5\nbreaker_failures = 100\n{}{}{}{}",
        (up("dead", dead) + "priority = 0\nmodels = [\"m\"]\n"),
        (up("bad", bad.port) + "priority = 1\nmodels = [\"m\"]\n"),
        (up("busy", busy.port) + "priority = 2\nmodels = [\"m\"]\n"),
        (up("good", good.port) + "priority = 3\nmodels = [\"m\"]\n"),
    );
    // `dead` shares priority 0 and carries its models line from the replace above.
    let r = router(&cfg);
    let app = standalone(r.clone(), None);
    let (s, who, v) = ask(&app, "m").await;
    assert_eq!((s, who.as_deref()), (StatusCode::OK, Some("good")), "{v}");
    assert_eq!(bad.hits.load(Ordering::SeqCst), 1);
    assert_eq!(busy.hits.load(Ordering::SeqCst), 1);
    let st = r.stats();
    let by = |n: &str| {
        st.as_array()
            .unwrap()
            .iter()
            .find(|u| u["name"] == n)
            .unwrap()
            .clone()
    };
    assert_eq!(by("dead")["failures"], 1);
    assert_eq!(by("bad")["failures"], 1);
    assert_eq!(by("busy")["failures"], 0, "429 is busy, not broken");
    assert_eq!(by("good")["fallbacks_in"], 1);
}

#[tokio::test]
async fn all_candidates_failing_is_a_gateway_error_and_the_retry_limit_holds() {
    let (a, b, c) = (
        mock("a", &["m"], Mode::Fail503).await,
        mock("b", &["m"], Mode::Fail503).await,
        mock("c", &["m"], Mode::Fail503).await,
    );
    let cfg = format!(
        "[settings]\nretries = 1\nbreaker_failures = 100\n{}{}{}",
        up("a", a.port) + "models = [\"m\"]\npriority = 0\n",
        up("b", b.port) + "models = [\"m\"]\npriority = 1\n",
        up("c", c.port) + "models = [\"m\"]\npriority = 2\n",
    );
    let app = standalone(router(&cfg), None);
    let (s, _, v) = ask(&app, "m").await;
    assert_eq!(s, StatusCode::BAD_GATEWAY, "{v}");
    // 1 try + 1 retry: the third engine is not asked.
    assert_eq!(c.hits.load(Ordering::SeqCst), 0);
    assert_eq!(
        a.hits.load(Ordering::SeqCst) + b.hits.load(Ordering::SeqCst),
        2
    );
}

#[tokio::test]
async fn the_breaker_opens_after_failures_and_closes_after_a_good_trial() {
    let flaky = mock("flaky", &["m"], Mode::Fail503).await;
    let good = mock("good", &["m"], Mode::Ok).await;
    let cfg = format!(
        "[settings]\nbreaker_failures = 2\nbreaker_cooldown_s = 0.4\nhealth_interval_s = 1000\n{}{}",
        up("flaky", flaky.port) + "models = [\"m\"]\npriority = 0\n",
        up("good", good.port) + "models = [\"m\"]\npriority = 1\n",
    );
    let r = router(&cfg);
    let app = standalone(r.clone(), None);
    for _ in 0..2 {
        let (_, who, _) = ask(&app, "m").await;
        assert_eq!(who.as_deref(), Some("good"));
    }
    assert_eq!(flaky.hits.load(Ordering::SeqCst), 2);
    // Open: further requests do not even try it.
    for _ in 0..3 {
        ask(&app, "m").await;
    }
    assert_eq!(flaky.hits.load(Ordering::SeqCst), 2);
    assert_eq!(r.stats()[0]["state"], "open");
    // After the cooldown one trial goes through; it fails and opens the breaker again.
    tokio::time::sleep(Duration::from_millis(450)).await;
    ask(&app, "m").await;
    assert_eq!(flaky.hits.load(Ordering::SeqCst), 3);
    ask(&app, "m").await;
    assert_eq!(flaky.hits.load(Ordering::SeqCst), 3, "open again");
    // It recovers: the next trial succeeds and traffic returns to it.
    *flaky.mode.lock().unwrap() = Mode::Ok;
    tokio::time::sleep(Duration::from_millis(450)).await;
    let (_, who, _) = ask(&app, "m").await;
    assert_eq!(who.as_deref(), Some("flaky"));
    assert_eq!(r.stats()[0]["state"], "up");
}

#[tokio::test]
async fn the_probe_marks_dead_engines_down_and_brings_them_back() {
    let a = mock("a", &["m"], Mode::Ok).await;
    let dead = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let cfg = format!(
        "{}{}",
        up("a", a.port) + "priority = 1\n",
        up("dead", dead) + "models = [\"m\"]\npriority = 0\n",
    );
    let r = router(&cfg);
    r.probe_all().await;
    let st = r.stats();
    assert_eq!(st[0]["state"], "up");
    assert_eq!(st[1]["state"], "down");
    assert!(st[1]["last_error"].as_str().unwrap().contains("probe"));
    // The dead one has the priority but is skipped without a failed request.
    let app = standalone(r.clone(), None);
    let (_, who, _) = ask(&app, "m").await;
    assert_eq!(who.as_deref(), Some("a"));
    assert_eq!(r.stats()[1]["requests"], 0);
    // Only the dead one serves "x": a clear 503, not a hang.
    let only = router(&(up("dead", dead) + "models = [\"x\"]\n"));
    only.probe_all().await;
    let (s, _, v) = ask(&standalone(only, None), "x").await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{v}");
}

#[test]
fn weights_split_the_load_inside_a_priority() {
    let cfg = "[[upstream]]\nname=\"a\"\nurl=\"http://127.0.0.1:1\"\nweight=3\nmodels=[\"m\"]\n\
               [[upstream]]\nname=\"b\"\nurl=\"http://127.0.0.1:2\"\nweight=1\nmodels=[\"m\"]\n\
               [[upstream]]\nname=\"c\"\nurl=\"http://127.0.0.1:3\"\npriority=1\nmodels=[\"m\"]\n";
    let r = Router::new(RouterConfig::parse(cfg).unwrap(), None);
    let mut first = [0usize; 3];
    for _ in 0..4000 {
        let p = r.plan("m");
        assert_eq!(p.len(), 3);
        assert_eq!(
            p[2].target,
            Target::Remote(2),
            "the lower priority is always last"
        );
        if let Target::Remote(i) = p[0].target {
            first[i] += 1;
        }
    }
    let share = first[0] as f64 / 4000.0;
    assert!((0.70..0.80).contains(&share), "a got {share}");
    assert_eq!(first[2], 0);
}

#[tokio::test]
async fn aliases_give_an_ordered_list_with_model_renaming() {
    let (a, b) = (
        mock("a", &["real-a"], Mode::Fail503).await,
        mock("b", &["real-b"], Mode::Ok).await,
    );
    let cfg = format!(
        "{}{}[[alias]]\nname = \"smart\"\ntargets = [{{ upstream = \"a\", model = \"real-a\" }}, {{ upstream = \"b\", model = \"real-b\" }}]\n",
        up("a", a.port),
        up("b", b.port),
    );
    let r = router(&cfg);
    r.probe_all().await;
    let app = standalone(r.clone(), None);
    let (s, who, v) = ask(&app, "smart").await;
    assert_eq!((s, who.as_deref()), (StatusCode::OK, Some("b")), "{v}");
    assert_eq!(
        v["model"], "real-b",
        "the upstream is asked with its own name for the model"
    );
    // Listed with the models that are really there.
    let ids: Vec<String> = r
        .models(0)
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert!(
        ids.contains(&"smart".to_string())
            && ids.contains(&"real-a".to_string())
            && ids.contains(&"real-b".to_string()),
        "{ids:?}"
    );
}

#[tokio::test]
async fn upstreams_get_their_own_key_never_the_clients() {
    let a = mock("a", &["m"], Mode::Ok).await;
    let r = router(&(up("a", a.port) + "models = [\"m\"]\napi_key = \"secret-a\"\n"));
    let (_, _, v) = ask(&standalone(r, None), "m").await;
    assert_eq!(v["auth"], "Bearer secret-a");
    let r = router(&(up("a", a.port) + "models = [\"m\"]\n"));
    let (_, _, v) = ask(&standalone(r, None), "m").await;
    assert_eq!(
        v["auth"],
        Value::Null,
        "the client's key stays with the router"
    );
}

#[tokio::test]
async fn streams_pass_through_as_they_arrive() {
    let a = mock("a", &["m"], Mode::Stream).await;
    let app = standalone(router(&(up("a", a.port) + "models = [\"m\"]\n")), None);
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .body(Body::from(json!({"model": "m"}).to_string()))
        .unwrap();
    let t0 = Instant::now();
    let res = app.oneshot(req).await.unwrap();
    assert_eq!(res.headers()[header::CONTENT_TYPE], "text/event-stream");
    let mut body = res.into_body();
    let first = body.frame().await.unwrap().unwrap().into_data().unwrap();
    let first_at = t0.elapsed();
    assert_eq!(&first[..], b"data: chunk0\n\n");
    let mut rest = Vec::new();
    while let Some(f) = body.frame().await {
        rest.extend_from_slice(&f.unwrap().into_data().unwrap());
    }
    let total = t0.elapsed();
    assert!(
        String::from_utf8(rest)
            .unwrap()
            .ends_with("data: [DONE]\n\n")
    );
    // The first chunk was not held back until the end of the stream (~360 ms).
    assert!(
        first_at < Duration::from_millis(200),
        "first chunk after {first_at:?}"
    );
    assert!(total >= Duration::from_millis(300), "{total:?}");
}

#[tokio::test]
async fn the_local_model_takes_part_and_falls_back_when_busy() {
    let a = mock("a", &["m"], Mode::Ok).await;
    let cfg = RouterConfig::parse(&(up("a", a.port) + "models = [\"m\"]\npriority = 1\n")).unwrap();
    let r = Router::new(cfg, Some("m".into()));
    let ok = |_: Bytes| async { (StatusCode::OK, "local").into_response() };
    let busy = |_: Bytes| async { StatusCode::SERVICE_UNAVAILABLE.into_response() };
    let body = Bytes::from(json!({"model": "m"}).to_string());
    let h = HeaderMap::new();
    let res = r
        .handle(&Method::POST, "/v1/chat/completions", &h, body.clone(), ok)
        .await;
    assert_eq!(res.into_body().collect().await.unwrap().to_bytes(), "local");
    assert_eq!(a.hits.load(Ordering::SeqCst), 0);
    let res = r
        .handle(
            &Method::POST,
            "/v1/chat/completions",
            &h,
            body.clone(),
            busy,
        )
        .await;
    assert_eq!(
        res.headers()["x-rustico-upstream"],
        "a",
        "busy local → the other engine"
    );
    // A model nobody claims is the local model's, as without a router.
    let res = r
        .handle(
            &Method::POST,
            "/v1/chat/completions",
            &h,
            Bytes::from(json!({"model": "gpt-4"}).to_string()),
            ok,
        )
        .await;
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(r.stats()[0]["name"], "local");
}

#[tokio::test]
async fn the_standalone_router_guards_with_a_key_and_lists_models() {
    let a = mock("a", &["alpha"], Mode::Ok).await;
    let r = router(&(up("a", a.port)));
    r.probe_all().await;
    let app = standalone(r, Some("k".into()));
    let get = |uri: &str, key: Option<&str>| {
        let mut b = Request::builder().uri(uri);
        if let Some(k) = key {
            b = b.header("authorization", format!("Bearer {k}"));
        }
        app.clone().oneshot(b.body(Body::empty()).unwrap())
    };
    assert_eq!(get("/health", None).await.unwrap().status(), StatusCode::OK);
    assert_eq!(
        get("/v1/models", None).await.unwrap().status(),
        StatusCode::UNAUTHORIZED
    );
    let res = get("/v1/models", Some("k")).await.unwrap();
    let v: Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v["data"][0]["id"], "alpha");
    assert_eq!(v["data"][0]["owned_by"], "a");
    let res = get("/metrics", Some("k")).await.unwrap();
    let text =
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(
        text.contains("rustico_router_up{upstream=\"a\"} 1"),
        "{text}"
    );
}

#[test]
fn bad_configs_are_refused_with_a_reason() {
    let e = |t: &str| RouterConfig::parse(t).unwrap_err().to_string();
    assert!(e("[[upstream]]\nname=\"a\"\nurl=\"https://x\"").contains("http://"));
    assert!(
        e("[[upstream]]\nname=\"a\"\nurl=\"http://x\"\n[[upstream]]\nname=\"a\"\nurl=\"http://y\"")
            .contains("repeated")
    );
    assert!(e("[[upstream]]\nname=\"local\"\nurl=\"http://x\"").contains("reserved"));
    assert!(e("[[upstream]]\nname=\"a\"\nurl=\"http://x\"\nweight=0").contains("weight"));
    assert!(e("[[alias]]\nname=\"s\"\ntargets=[\"nope\"]").contains("unknown upstream"));
    assert!(e("[[alias]]\nname=\"s\"\ntargets=[]").contains("no targets"));
    assert!(e("[settings]\nretries = \"x\"").contains("router config"));
    // The documented example parses.
    RouterConfig::parse(include_str!("../../../docs/router.example.toml")).unwrap();
    RouterConfig::parse(include_str!("../../../docker/router.compose.toml")).unwrap();
}
