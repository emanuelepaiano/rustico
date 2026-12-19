//! Loading and unloading the model while the server keeps running.
//!
//! The process that owns the model (the supervisor in `rustico-cli`) and the HTTP handlers share a
//! [`ModelControl`]: the supervisor publishes the state (loading, loaded, unloading, unloaded) and
//! waits for commands; the handlers ask for a load or an unload, and a request that arrives
//! while the model is unloaded waits for it to be loaded again.

use serde_json::{Value, json};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelState {
    Loading,
    Loaded,
    Unloading,
    Unloaded,
}

impl ModelState {
    pub fn name(self) -> &'static str {
        match self {
            ModelState::Loading => "loading",
            ModelState::Loaded => "loaded",
            ModelState::Unloading => "unloading",
            ModelState::Unloaded => "unloaded",
        }
    }
}

/// What the supervisor is asked to do next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    Load,
    Quit,
}

struct Inner {
    state: ModelState,
    since: Instant,
    load_wanted: bool,
    quit: bool,
    /// Why the last load failed (cleared by the next load).
    error: Option<String>,
    loads: u64,
}

pub struct ModelControl {
    inner: Mutex<Inner>,
    cv: Condvar,
    /// Whether the model can be unloaded at all (false when there is no supervisor).
    can_unload: bool,
    /// Unload after this long without work (`--idle-unload`).
    idle_unload: Option<Duration>,
}

impl ModelControl {
    /// A model that is always there: nothing to load or unload.
    pub fn fixed() -> Self {
        Self::build(ModelState::Loaded, false, None)
    }

    /// For a supervisor: starts in `Loading`.
    pub fn managed(idle_unload: Option<Duration>) -> Self {
        Self::build(ModelState::Loading, true, idle_unload)
    }

    fn build(state: ModelState, can_unload: bool, idle_unload: Option<Duration>) -> Self {
        Self {
            inner: Mutex::new(Inner {
                state,
                since: Instant::now(),
                load_wanted: false,
                quit: false,
                error: None,
                loads: u64::from(state == ModelState::Loaded),
            }),
            cv: Condvar::new(),
            can_unload,
            idle_unload,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn can_unload(&self) -> bool {
        self.can_unload
    }

    pub fn idle_unload(&self) -> Option<Duration> {
        self.idle_unload
    }

    pub fn state(&self) -> ModelState {
        self.lock().state
    }

    /// Supervisor: publishes a new state.
    pub fn set_state(&self, s: ModelState) {
        let mut g = self.lock();
        if g.state != s {
            g.state = s;
            g.since = Instant::now();
            if s == ModelState::Loaded {
                g.loads += 1;
                g.error = None;
            }
        }
        if s != ModelState::Unloaded {
            g.load_wanted = false;
        }
        self.cv.notify_all();
    }

    /// Supervisor: a load failed; the model stays unloaded until someone asks again.
    pub fn load_failed(&self, why: String) {
        let mut g = self.lock();
        g.error = Some(why);
        g.state = ModelState::Unloaded;
        g.since = Instant::now();
        g.load_wanted = false;
        self.cv.notify_all();
    }

    /// `Loaded → Unloading`; false when there is nothing to unload (or it cannot be). The caller
    /// then makes the scheduler stop.
    pub fn begin_unload(&self) -> bool {
        if !self.can_unload {
            return false;
        }
        let mut g = self.lock();
        if g.state != ModelState::Loaded {
            return false;
        }
        g.state = ModelState::Unloading;
        g.since = Instant::now();
        self.cv.notify_all();
        true
    }

    /// Handlers: asks for a load when the model is unloaded. Returns the state afterwards.
    pub fn request_load(&self) -> ModelState {
        let mut g = self.lock();
        if g.state == ModelState::Unloaded {
            g.load_wanted = true;
            g.error = None;
            self.cv.notify_all();
        }
        g.state
    }

    /// Server shutting down: wakes the supervisor.
    pub fn quit(&self) {
        self.lock().quit = true;
        self.cv.notify_all();
    }

    pub fn quitting(&self) -> bool {
        self.lock().quit
    }

    /// Supervisor, while unloaded: blocks until a load is asked for or the server stops.
    pub fn wait_next(&self) -> Next {
        let mut g = self.lock();
        loop {
            if g.quit {
                return Next::Quit;
            }
            if g.load_wanted {
                g.load_wanted = false;
                return Next::Load;
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Handlers (blocking): makes sure the model is loaded, loading it if need be. `Err` carries
    /// the reason (a failed load, a timeout, the server stopping).
    pub fn ensure_loaded(&self, timeout: Duration) -> Result<(), String> {
        let end = Instant::now() + timeout;
        let mut g = self.lock();
        loop {
            match g.state {
                ModelState::Loaded => return Ok(()),
                ModelState::Unloaded => {
                    if let Some(e) = &g.error {
                        return Err(format!("the model could not be loaded: {e}"));
                    }
                    if !self.can_unload {
                        return Err("no model".into());
                    }
                    g.load_wanted = true;
                    self.cv.notify_all();
                }
                ModelState::Loading | ModelState::Unloading => {}
            }
            if g.quit {
                return Err("the server is stopping".into());
            }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err("timed out waiting for the model to load".into());
            }
            g = self
                .cv
                .wait_timeout(g, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
    }

    pub fn status(&self) -> Value {
        let g = self.lock();
        json!({
            "state": g.state.name(),
            "since_s": g.since.elapsed().as_secs_f64(),
            "can_unload": self.can_unload,
            "idle_unload_s": self.idle_unload.map(|d| d.as_secs_f64()),
            "loads": g.loads,
            "error": g.error,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn a_request_waits_for_the_load_and_the_supervisor_sees_it() {
        let c = Arc::new(ModelControl::managed(None));
        c.set_state(ModelState::Loaded);
        assert!(c.begin_unload());
        assert!(!c.begin_unload(), "only once");
        c.set_state(ModelState::Unloaded);
        let sup = {
            let c = c.clone();
            std::thread::spawn(move || {
                assert_eq!(c.wait_next(), Next::Load);
                c.set_state(ModelState::Loading);
                std::thread::sleep(Duration::from_millis(50));
                c.set_state(ModelState::Loaded);
            })
        };
        assert_eq!(c.ensure_loaded(Duration::from_secs(5)), Ok(()));
        sup.join().unwrap();
        assert_eq!(c.state(), ModelState::Loaded);
    }

    #[test]
    fn a_failed_load_is_reported_not_retried() {
        let c = ModelControl::managed(None);
        c.load_failed("out of memory".into());
        let e = c.ensure_loaded(Duration::from_secs(1)).unwrap_err();
        assert!(e.contains("out of memory"), "{e}");
        assert_eq!(c.request_load(), ModelState::Unloaded);
        assert!(
            c.status()["error"].is_null(),
            "asking again clears the error"
        );
    }

    #[test]
    fn a_fixed_model_cannot_be_unloaded_and_quit_wakes_the_supervisor() {
        let f = ModelControl::fixed();
        assert!(!f.begin_unload());
        assert_eq!(f.ensure_loaded(Duration::from_millis(10)), Ok(()));
        let c = Arc::new(ModelControl::managed(None));
        c.set_state(ModelState::Unloaded);
        let w = {
            let c = c.clone();
            std::thread::spawn(move || c.wait_next())
        };
        std::thread::sleep(Duration::from_millis(20));
        c.quit();
        assert_eq!(w.join().unwrap(), Next::Quit);
    }
}
