//! `rustico ngram-build`: a static n-gram cache from a text corpus (M6), for the speculative
//! drafter (`serve --ngram-static`).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use clap::Args as ClapArgs;
use rustico_spec::ngram::NgramCache;
use rustico_tokenizer::Tokenizer;

#[derive(ClapArgs)]
pub struct Args {
    /// A .gguf of the model the cache is for (only its tokenizer is read).
    #[arg(long)]
    model: PathBuf,
    /// Text files or directories (searched recursively; only UTF-8 files are used).
    #[arg(required = true)]
    corpus: Vec<PathBuf>,
    /// The cache file to write.
    #[arg(long)]
    out: PathBuf,
    /// Longest context, in tokens.
    #[arg(long, default_value_t = 4)]
    n: usize,
    /// Drop continuations seen fewer times than this.
    #[arg(long, default_value_t = 2)]
    min_count: u32,
    /// Keep at most this many contexts (the most frequent).
    #[arg(long, default_value_t = 8_000_000)]
    max_entries: usize,
    /// Add to the cache already in `--out` instead of replacing it.
    #[arg(long)]
    append: bool,
    /// Treat the text as plain (do not parse special tokens such as `<|im_start|>`).
    #[arg(long)]
    no_special: bool,
}

/// What makes token ids comparable: the vocabulary itself (not the quantization of the model).
pub fn tokenizer_tag(tok: &Tokenizer) -> u64 {
    let mut parts = vec![format!("vocab:{}", tok.n_vocab())];
    parts.extend((0..tok.n_vocab() as u32).map(|t| {
        let b = tok.token_bytes(t, true);
        format!("{}", rustico_kv::disk::fnv64(0xcbf2_9ce4_8422_2325, &b))
    }));
    let refs: Vec<&str> = parts.iter().map(String::as_str).collect();
    rustico_kv::disk::tag_of(&refs)
}

fn files_of(p: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if p.is_dir() {
        let mut ents: Vec<_> = std::fs::read_dir(p)
            .with_context(|| format!("reading {}", p.display()))?
            .flatten()
            .map(|e| e.path())
            .collect();
        ents.sort();
        for e in ents {
            files_of(&e, out)?;
        }
    } else if p.is_file() {
        out.push(p.to_path_buf());
    } else {
        bail!("{}: no such file or directory", p.display());
    }
    Ok(())
}

pub fn run(a: &Args) -> Result<()> {
    if a.n == 0 {
        bail!("--n must be at least 1");
    }
    let f = rustico_gguf::GgufFile::open(&a.model)
        .with_context(|| format!("opening {}", a.model.display()))?;
    let tok = Tokenizer::from_gguf(&f.header)?;
    let tag = tokenizer_tag(&tok);
    let mut cache = match (a.append, NgramCache::load(&a.out, tag)) {
        (true, Some(c)) if c.n_max() == a.n => c,
        (true, Some(_)) => bail!("--append: {} was built with another --n", a.out.display()),
        _ => NgramCache::new(a.n),
    };
    let mut files = Vec::new();
    for p in &a.corpus {
        files_of(p, &mut files)?;
    }
    let (mut n_files, mut n_tokens) = (0usize, 0usize);
    for p in &files {
        let Ok(text) = std::fs::read_to_string(p) else {
            continue; // not UTF-8 text
        };
        // In pieces of about 1 MiB cut at a line end: bounded memory, and no n-gram spans a cut.
        let mut rest = text.as_str();
        while !rest.is_empty() {
            let mut cut = rest.len().min(1 << 20);
            while !rest.is_char_boundary(cut) {
                cut += 1;
            }
            if cut < rest.len()
                && let Some(nl) = rest[..cut].rfind('\n')
            {
                cut = nl + 1;
            }
            let (piece, tail) = rest.split_at(cut);
            let ids = tok.encode(piece, false, !a.no_special);
            n_tokens += ids.len();
            cache.observe(&ids, 0);
            rest = tail;
        }
        n_files += 1;
    }
    let before = cache.len();
    cache.prune_rare(a.min_count);
    cache.trim(a.max_entries);
    cache
        .save(&a.out, tag)
        .with_context(|| format!("writing {}", a.out.display()))?;
    eprintln!(
        "{n_files} files, {n_tokens} tokens: {before} contexts, {} kept (min count {}) → {} ({} bytes)",
        cache.len(),
        a.min_count,
        a.out.display(),
        std::fs::metadata(&a.out).map_or(0, |m| m.len())
    );
    Ok(())
}
