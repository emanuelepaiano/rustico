//! Writes the warnings and errors the crates report through `tracing` to stderr, one line each,
//! where the server's own log (`/api/logs`) and `docker logs` pick them up. Nothing below a
//! warning: the commands print what they are doing themselves.

use std::fmt::Write as _;

use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Level, Metadata, Subscriber};

/// From now on, for the whole process.
pub fn init() {
    // Fails only when one is installed already.
    let _ = tracing::subscriber::set_global_default(Lines(|l: &str| eprintln!("{l}")));
}

/// Hands each message to the function, as a line.
struct Lines<F>(F);

#[derive(Default)]
struct Text {
    message: String,
    fields: String,
}

impl Visit for Text {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let _ = if field.name() == "message" {
            write!(self.message, "{value:?}")
        } else {
            write!(self.fields, " {}={value:?}", field.name())
        };
    }
}

impl<F: Fn(&str) + Send + Sync + 'static> Subscriber for Lines<F> {
    fn enabled(&self, m: &Metadata<'_>) -> bool {
        m.is_event() && *m.level() <= Level::WARN && m.target().starts_with("rustico")
    }

    fn event(&self, e: &Event<'_>) {
        let mut t = Text::default();
        e.record(&mut t);
        let level = if *e.metadata().level() == Level::ERROR {
            "error"
        } else {
            "warning"
        };
        (self.0)(&format!("{level}: {}{}", t.message, t.fields).replace('\n', " "));
    }

    // No spans.
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;

    #[test]
    fn warnings_and_errors_are_written() {
        let out = Arc::new(Mutex::new(Vec::new()));
        let o = out.clone();
        let sub = Lines(move |l: &str| o.lock().unwrap().push(l.to_string()));
        tracing::subscriber::with_default(sub, || {
            tracing::info!("not this");
            tracing::warn!("freed {} MiB\nof memory", 3);
            tracing::error!(target: "rustico_server", id = 7, "request failed");
            tracing::error!(target: "hyper", "nor this");
        });
        assert_eq!(
            *out.lock().unwrap(),
            [
                "warning: freed 3 MiB of memory",
                "error: request failed id=7"
            ]
        );
    }
}
