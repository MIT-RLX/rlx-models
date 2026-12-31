// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 RLX contributors.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, version 3.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! Finding and reading the files of a model.

use std::borrow::Cow;

use anyhow::{Context, Result, anyhow, bail};
use rlx_core::AssetSource;
use rlx_gguf::GgufFile;

use crate::config::Config;
use crate::tokenizer::Tokenizer;
use crate::weights::Weights;

const PACKAGE: &str = "model.safetensors";

/// A weights file. One in a folder is mapped, so that its pages are not kept.
enum Bytes<'a> {
    Read(Cow<'a, [u8]>),
    #[cfg(unix)]
    Mapped(memmap2::Mmap),
}

impl std::ops::Deref for Bytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Read(bytes) => bytes,
            #[cfg(unix)]
            Bytes::Mapped(map) => map,
        }
    }
}

impl<'a> Bytes<'a> {
    fn open(files: &'a AssetSource, name: &str) -> Result<Self> {
        #[cfg(unix)]
        if let Some(folder) = files.dir_path()
            && let Ok(file) = std::fs::File::open(folder.join(name))
        {
            // SAFETY: the map is only read, and a model's file is not changed while it is loaded.
            let map = unsafe { memmap2::Mmap::map(&file) };
            return map.map(Bytes::Mapped).with_context(|| name.to_string());
        }
        files.read(name).map(Bytes::Read)
    }
}

enum Data<'a> {
    Package(Bytes<'a>),
    Gguf(Vec<(String, GgufFile, Bytes<'a>)>),
}

/// A model's files, read.
pub struct Checkpoint<'a> {
    pub config: Config,
    pub tokenizer: Tokenizer,
    data: Data<'a>,
}

impl<'a> Checkpoint<'a> {
    /// Read the weights in the file `weights` and what belongs to them. Without a name, the
    /// Q8_0 GGUF file is preferred, then any other, then `model.safetensors`.
    pub fn open(files: &'a AssetSource, weights: Option<&str>) -> Result<Self> {
        let names = files.names().unwrap_or_default();
        let mut gguf: Vec<&String> = names
            .iter()
            .filter(|n| n.ends_with(".gguf") && !is_companion(n))
            .collect();
        gguf.sort_by_key(|n| (!n.to_lowercase().contains("q8_0"), n.to_string()));
        let name = match (weights, gguf.first()) {
            (Some(name), _) => name,
            (None, Some(name)) => name.as_str(),
            (None, None) if files.exists(PACKAGE) => PACKAGE,
            (None, None) => bail!("no weights found, looked for *.gguf and {PACKAGE}"),
        };
        if !name.ends_with(".gguf") {
            let config = Config::parse(&files.read_to_string("config.json")?)?;
            let tokenizer = Tokenizer::from_json(&files.read_to_string("tokenizer.json")?, 0, None)
                .context("tokenizer.json")?;
            let data = Data::Package(Bytes::open(files, name)?);
            return Self::checked(config, tokenizer, data);
        }

        let first = read_gguf(files, name)?;
        let architecture = |f: &GgufFile| {
            let name = f.metadata.get("general.architecture");
            name.and_then(|v| v.as_str()).unwrap_or("").to_string()
        };
        let is = architecture(&first.1);
        if is != "zonos3" {
            bail!("{name} holds {is:?}, not a zonos3 language model");
        }
        // ggml-org keeps the audio embeddings with the codec, Zyphra with the language model.
        let (wanted, hint) = match first.1.tensors.contains_key("token_embd.weight") {
            true => ("clip", "mmproj"),
            false => ("mossdual_istft", "zac"),
        };
        let second = (names.iter())
            .find(|n| n.ends_with(".gguf") && is_companion(n) && base(n).contains(hint))
            .ok_or_else(|| anyhow!("{name} needs the codec's file, {hint}*.gguf, next to it"))?;
        let second = read_gguf(files, second)?;
        if architecture(&second.1) != wanted {
            bail!("{} is not the codec that belongs to {name}", second.0);
        }
        let config = Config::from_gguf(&first.1).with_context(|| name.to_string())?;
        let tokenizer = Tokenizer::from_gguf(&first.1).with_context(|| name.to_string())?;
        Self::checked(config, tokenizer, Data::Gguf(vec![first, second]))
    }

    fn checked(config: Config, tokenizer: Tokenizer, data: Data<'a>) -> Result<Self> {
        if tokenizer.size() > config.lm.text_vocab {
            bail!(
                "the tokenizer has {} tokens, the model {}",
                tokenizer.size(),
                config.lm.text_vocab
            );
        }
        Ok(Self {
            config,
            tokenizer,
            data,
        })
    }

    /// The tensors, still in the files' memory.
    pub fn weights(&self) -> Result<Weights<'_>> {
        let cuts = self.config.cuts();
        let mut out = Weights::default();
        match &self.data {
            Data::Package(bytes) => out = Weights::safetensors(bytes, &cuts).context(PACKAGE)?,
            Data::Gguf(files) => {
                for (name, header, bytes) in files {
                    (out.add_gguf(header, bytes, &cuts)).with_context(|| name.clone())?;
                }
            }
        }
        out.name_last_query(2 * self.config.lm.n_layers)?;
        Ok(out)
    }
}

fn base(name: &str) -> String {
    name.rsplit('/').next().unwrap_or(name).to_lowercase()
}

/// Whether a GGUF file is the second of a pair, by its name.
fn is_companion(name: &str) -> bool {
    ["mmproj", "zac"].iter().any(|n| base(name).contains(n))
}

fn read_gguf<'a>(files: &'a AssetSource, name: &str) -> Result<(String, GgufFile, Bytes<'a>)> {
    let bytes = Bytes::open(files, name)?;
    // The header only: the file is large and already in memory.
    let header = GgufFile::header_from_bytes(&bytes).map_err(|e| anyhow!("{name}: {e}"))?;
    Ok((name.to_string(), header, bytes))
}
