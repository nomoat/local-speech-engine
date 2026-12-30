//! Dictation with TinyASR. Reads the same audio as asr-live (raw 16 kHz mono
//! s16le) and writes the same JSON events, so the Mac app drives both alike.
//!
//!     asr-tiny --model zh.tzf --language zh-Hans [--hotword <word>]... [--text] [file | -]
//!
//! The models are read from $ASR_MODEL/tinyasr. TinyASR brings its own voice
//! detector (Silero) and reads each sentence again before it is final, so
//! there is no second-pass process here.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use tinyasr::{Event, Models, Options, Session, Transcription, Word, DEFAULT_BEAM, DEFAULT_CONTEXT_SCORE};

/// The library's measured best on Apple silicon.
const THREADS: usize = 4;
/// 320 ms: the streaming step of the model.
const BLOCK: usize = 10_240;

struct Arguments {
    model: String,
    language: String,
    hotwords: Vec<String>,
    text: bool,
    input: Option<String>,
}

fn arguments() -> Result<Arguments, String> {
    let mut parsed = Arguments { model: String::new(), language: String::new(), hotwords: vec![], text: false, input: None };
    let mut rest = std::env::args().skip(1);
    while let Some(argument) = rest.next() {
        let mut value = || rest.next().ok_or(format!("{argument} needs a value"));
        match argument.as_str() {
            "--model" => parsed.model = value()?,
            "--language" => parsed.language = value()?,
            "--hotword" => parsed.hotwords.push(value()?),
            "--text" => parsed.text = true,
            "-" => parsed.input = None,
            name if name.starts_with("--") => return Err(format!("unknown option {name}")),
            _ => parsed.input = Some(argument),
        }
    }
    if parsed.model.is_empty() || parsed.language.is_empty() {
        return Err("--model and --language are required".into());
    }
    Ok(parsed)
}

/// Chinese characters, kana, and full-width punctuation: written without spaces.
fn wide(c: char) -> bool {
    c >= '\u{2E80}'
}

/// The words as text. The library marks a sentence that stops in the middle
/// of a thought with "...". The speaker did not say that, so it is left out.
fn sentence<'a>(words: impl Iterator<Item = &'a Word>) -> String {
    let mut text = String::new();
    for word in words {
        if let (Some(last), Some(first)) = (text.chars().next_back(), word.text.chars().next()) {
            if !word.join && !(wide(last) && wide(first)) {
                text.push(' ');
            }
        }
        text.push_str(&word.text);
    }
    text.strip_suffix("...").map(str::to_owned).unwrap_or(text)
}

fn quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Sentences as asr-live events. A sentence is what the library makes final at once.
struct Report {
    out: io::Stdout,
    id: usize,
    begun: bool,
    shown: String,
}

impl Report {
    fn line(&mut self, line: String) -> io::Result<()> {
        let mut out = self.out.lock();
        writeln!(out, "{line}")?;
        out.flush()
    }

    fn begin(&mut self) -> io::Result<()> {
        if self.begun {
            return Ok(());
        }
        self.begun = true;
        self.line(format!("{{\"event\":\"begin\",\"sentence\":{},\"by\":\"tinyasr\"}}", self.id))
    }

    fn partial(&mut self, text: String) -> io::Result<()> {
        if text == self.shown {
            return Ok(());
        }
        self.begin()?;
        self.line(format!("{{\"event\":\"partial\",\"sentence\":{},\"text\":{}}}", self.id, quoted(&text)))?;
        self.shown = text;
        Ok(())
    }

    fn last(&mut self, text: String) -> io::Result<()> {
        self.begin()?;
        self.line(format!("{{\"event\":\"final\",\"sentence\":{},\"text\":{},\"source\":\"tinyasr\"}}", self.id, quoted(&text)))?;
        self.id += 1;
        self.begun = false;
        self.shown.clear();
        Ok(())
    }
}

fn samples(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(2).map(|pair| f32::from(i16::from_le_bytes([pair[0], pair[1]])) / 32_768.0).collect()
}

fn run() -> Result<(), String> {
    let arguments = arguments()?;
    let folder = PathBuf::from(std::env::var_os("ASR_MODEL").ok_or("ASR_MODEL is not set")?).join("tinyasr");
    let mut models = Models::load_file(folder.join(&arguments.model), folder.join("silero_vad.onnx"))?;
    models.set_threads(THREADS);
    let hotwords: Vec<&str> = arguments.hotwords.iter().map(String::as_str).collect();
    let mut input: Box<dyn Read> = match &arguments.input {
        Some(path) => Box::new(File::open(path).map_err(|e| e.to_string())?),
        None => Box::new(io::stdin()),
    };

    if arguments.text {
        // A finished recording: whole sentences only, one line for each piece.
        let mut bytes = Vec::new();
        input.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        let mut recording = Transcription::new(&models, &arguments.language, DEFAULT_BEAM)?;
        recording.set_context_phrases(&hotwords, DEFAULT_CONTEXT_SCORE);
        recording.push(&samples(&bytes));
        recording.finish();
        for words in recording {
            let text = sentence(words.iter());
            if !text.is_empty() {
                println!("{text}");
            }
        }
        return Ok(());
    }

    let mut session = Session::new(&models, &arguments.language, Options::default())?;
    session.set_context_phrases(&hotwords, DEFAULT_CONTEXT_SCORE);
    let mut report = Report { out: io::stdout(), id: 0, begun: false, shown: String::new() };
    let mut buffer = [0u8; BLOCK];
    let mut kept = 0; // the first byte of a sample that a read cut in two
    loop {
        let count = match input.read(&mut buffer[kept..]) {
            Ok(count) => count,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e.to_string()),
        };
        if count == 0 {
            break;
        }
        let filled = kept + count;
        for event in session.push(&samples(&buffer[..filled])) {
            match event {
                Event::Commit(words) => report.last(sentence(words.iter())),
                Event::Partial { open, tail } => report.partial(sentence(open.iter().chain(&tail))),
                Event::Replace(_) | Event::Eou { .. } => Ok(()),
            }
            .map_err(|e| e.to_string())?;
        }
        kept = filled % 2;
        if kept == 1 {
            buffer[0] = buffer[filled - 1];
        }
    }
    // The last reading of an open sentence. When it writes nothing, the text
    // that the user already saw stays.
    let mut closed = false;
    for event in session.finish() {
        if let Event::Commit(words) = event {
            closed = true;
            report.last(sentence(words.iter())).map_err(|e| e.to_string())?;
        }
    }
    if !closed && report.begun {
        let shown = std::mem::take(&mut report.shown);
        report.last(shown).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("asr-tiny: {message}");
            ExitCode::FAILURE
        }
    }
}
