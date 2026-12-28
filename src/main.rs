mod interactive;

use clap::Parser;
use rust_search_engine::{
    Error, Format, Index, OnnxEncoder, Scorer, evaluation, read_corpus, snapshot,
};
use serde_json::{Value, json};
use std::{
    fs::File,
    io::{self, BufReader, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    time::Instant,
};

#[derive(Parser)]
#[command(about = "Offline semantic search with local ONNX inference")]
enum Command {
    /// Score up to 100 hits per judged development query.
    Evaluate {
        #[command(flatten)]
        data: Workload,
        /// BEIR train.tsv. Keep the official test split held out.
        #[arg(long)]
        qrels: PathBuf,
    },
    /// Measure sequential vector and local text search on preselected development queries.
    Bench {
        #[command(flatten)]
        data: Workload,
        /// The Milestone 1 timing protocol fixes K at 10.
        #[arg(long, default_value_t=10, value_parser=clap::value_parser!(u8).range(10..=10))]
        top_k: u8,
    },
    /// Validate a corpus and atomically publish its index.
    Build {
        #[arg(long, value_enum)]
        format: Format,
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        bundle: PathBuf,
        #[arg(long)]
        index: PathBuf,
    },
    /// Load a snapshot and embed only the query.
    Search {
        #[command(flatten)]
        options: SearchOptions,
        #[arg(long, value_parser = parse_query)]
        query: String,
    },
    /// Search repeatedly with a loaded snapshot and model. Type exit or quit to stop.
    Interactive(SearchOptions),
}

#[derive(clap::Args)]
struct SearchOptions {
    #[arg(long)]
    index: PathBuf,
    #[arg(long)]
    bundle: PathBuf,
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u8).range(1..=100))]
    top_k: u8,
    #[arg(long, value_enum, default_value_t=Scorer::default())]
    scorer: Scorer,
}

#[derive(clap::Args)]
struct Workload {
    #[arg(long, value_enum, default_value_t=Scorer::default())]
    scorer: Scorer,
    #[arg(long)]
    index: PathBuf,
    #[arg(long)]
    bundle: PathBuf,
    /// Use the development file produced by stage4/prepare.py.
    #[arg(long)]
    queries: PathBuf,
}

fn open(index: &Path, bundle: &Path, scorer: Scorer) -> Result<(Index, OnnxEncoder), ExitCode> {
    let loaded = snapshot::load(index).map_err(at(index))?;
    let encoder = OnnxEncoder::from_bundle(bundle).map_err(at(bundle))?;
    Ok((loaded.with_scorer(scorer), encoder))
}

fn parse_query(query: &str) -> Result<String, String> {
    if query.trim().is_empty() || query.len() > 4096 {
        return Err("expected nonblank text of at most 4096 UTF-8 bytes".into());
    }
    Ok(query.into())
}

fn report(value: Value, published: bool) -> Result<(), ExitCode> {
    let mut out = io::stdout().lock();
    writeln!(out, "{value}")
        .and_then(|()| out.flush())
        .map_err(|e| {
            if published {
                eprintln!("snapshot already published");
            }
            eprintln!("cannot write JSON report: {e}");
            ExitCode::FAILURE
        })
}

fn at(path: &Path) -> impl FnOnce(Error) -> ExitCode + '_ {
    |error| {
        eprintln!("{}: {error}", path.display());
        match error {
            Error::Durability(_) => ExitCode::from(3),
            _ => ExitCode::FAILURE,
        }
    }
}

fn run(command: Command) -> Result<(), ExitCode> {
    let start = Instant::now();
    match command {
        Command::Evaluate { data, qrels } => {
            if qrels.file_name().is_some_and(|name| name == "test.tsv") {
                eprintln!("official test judgments are reserved for final reporting");
                return Err(ExitCode::from(2));
            }
            let (index, mut encoder) = open(&data.index, &data.bundle, data.scorer)?;
            let value = evaluation::evaluate(&index, &mut encoder, &data.queries, &qrels)
                .map_err(at(&data.queries))?;
            report(value, false)
        }
        Command::Bench { data, .. } => {
            let (index, mut encoder) = open(&data.index, &data.bundle, data.scorer)?;
            let value = evaluation::bench(&index, &mut encoder, &data.queries)
                .map_err(at(&data.queries))?;
            report(value, false)
        }
        Command::Build {
            format,
            corpus,
            bundle,
            index,
        } => {
            if let Ok(target) = index.canonicalize()
                && [&corpus, &bundle]
                    .iter()
                    .any(|p| p.canonicalize().is_ok_and(|input| input == target))
            {
                eprintln!("--index cannot replace --corpus or --bundle");
                return Err(ExitCode::from(2));
            }
            let file = File::open(&corpus).map_err(|e| {
                eprintln!("{}: {e}", corpus.display());
                ExitCode::FAILURE
            })?;
            let validated = read_corpus(BufReader::new(file), format).map_err(at(&corpus))?;
            let validation = start.elapsed();
            let mut encoder = OnnxEncoder::from_bundle(&bundle).map_err(at(&bundle))?;
            let model_load = start.elapsed() - validation;
            let built = Index::from_corpus(validated, &mut encoder).map_err(at(&corpus))?;
            let publish_start = Instant::now();
            snapshot::publish(&index, &built).map_err(at(&index))?;
            let publication = publish_start.elapsed();
            let total = start.elapsed();
            report(
                json!({
                    "index":index.to_string_lossy(),
                    "source_sha256":built.source_sha256().iter().map(|b|format!("{b:02x}")).collect::<String>(),
                    "document_count":built.documents().len(),
                    "document_embeddings_generated":encoder.documents_encoded(),
                    "truncation_count":built.stats.truncated_ids.len(),
                    "truncated_ids":built.stats.truncated_ids,
                    "validation_ms":validation.as_secs_f64()*1000.0,
                    "model_load_ms":model_load.as_secs_f64()*1000.0,
                    "embedding_ms":built.stats.embedding_time.as_secs_f64()*1000.0,
                    "publication_ms":publication.as_secs_f64()*1000.0,
                    "elapsed_ms":total.as_secs_f64()*1000.0,
                    "documents_per_second":built.documents().len() as f64/total.as_secs_f64()
                }),
                true,
            )
        }
        Command::Search { options, query } => {
            let (loaded, mut encoder) = open(&options.index, &options.bundle, options.scorer)?;
            let results = loaded
                .search(&mut encoder, &query, options.top_k.into())
                .map_err(at(&options.bundle))?;
            report(
                results.report(encoder.documents_encoded(), start.elapsed()),
                false,
            )
        }
        Command::Interactive(options) => {
            let (loaded, mut encoder) = open(&options.index, &options.bundle, options.scorer)?;
            interactive::run(&loaded, &mut encoder, options.top_k.into()).map_err(|e| {
                eprintln!("interactive search: {e}");
                ExitCode::FAILURE
            })
        }
    }
}

fn main() -> ExitCode {
    match run(Command::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(code) => code,
    }
}

#[test]
fn post_commit_warning_has_a_distinct_exit_code() {
    let error = Error::Durability(io::Error::other("injected directory sync error"));
    assert_eq!(at(Path::new("index.rse"))(error), ExitCode::from(3));
}
