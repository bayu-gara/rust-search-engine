use rust_search_engine::{Encoder, Error, Index};
use std::io::{self, BufRead, Write};

// Keep each field on one line and never print terminal controls from a document.
fn display(text: &str, limit: usize) -> String {
    let mut chars = text
        .trim()
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c });
    let mut line: String = chars.by_ref().take(limit).collect();
    if chars.next().is_some() {
        line.push('…');
    }
    line
}

pub fn run(index: &Index, encoder: &mut impl Encoder, k: usize) -> io::Result<()> {
    let mut input = io::stdin().lock().split(b'\n');
    let mut out = io::stdout().lock();
    writeln!(out, "Type exit or quit to finish.")?;
    loop {
        writeln!(out, "What do you want to find?")?;
        out.flush()?;
        let Some(line) = input.next() else {
            return Ok(());
        };
        let line = line?;
        let Ok(text) = std::str::from_utf8(&line) else {
            eprintln!("invalid query: expected UTF-8 text");
            continue;
        };
        let query = text.strip_suffix('\r').unwrap_or(text);
        if query.trim().eq_ignore_ascii_case("exit") || query.trim().eq_ignore_ascii_case("quit") {
            return Ok(());
        }

        let results = match index.search(encoder, query, k) {
            Ok(results) => results,
            Err(e @ Error::Query(_)) => {
                eprintln!("{e}");
                continue;
            }
            Err(e) => return Err(io::Error::other(e)),
        };
        if results.query_truncated {
            writeln!(out, "Query truncated to the model's token limit.")?;
        }
        for (rank, hit) in results.hits.iter().enumerate() {
            let doc = hit.document;
            let title = if doc.title.trim().is_empty() {
                &doc.id
            } else {
                &doc.title
            };
            writeln!(
                out,
                "\n{}. {}  (similarity {:.6})",
                rank + 1,
                display(title, usize::MAX),
                hit.score
            )?;
            if let Some(url) = doc.url.as_deref().filter(|s| !s.trim().is_empty()) {
                writeln!(out, "   {}", display(url, usize::MAX))?;
            }
            writeln!(out, "   {}", display(&doc.content, 200))?;
        }
        writeln!(out)?;
    }
}

#[test]
fn excerpt_respects_unicode_and_removes_terminal_controls() {
    assert_eq!(display(" café\n東京 ", 6), "café 東…");
    assert_eq!(display("🦀\x1b!", 3), "🦀 !");
}
