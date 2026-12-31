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

//! Tensors by name, checked against what a network needs.

use std::collections::{BTreeMap, HashSet};

use anyhow::{Context, Result, ensure};

/// Names and shapes a network reads, in the checkpoint's own terms.
#[derive(Clone, Debug, Default)]
pub struct Manifest {
    shapes: Vec<(String, Vec<usize>)>,
    /// Matrices of linear layers and convolutions, used the other way round.
    matrices: HashSet<String>,
}

impl Manifest {
    pub fn add(&mut self, name: impl Into<String>, shape: &[usize]) {
        self.shapes.push((name.into(), shape.to_vec()));
    }

    /// The `[out, in]` matrix of a linear layer.
    pub fn matrix(&mut self, name: impl Into<String>, shape: &[usize]) {
        let name = name.into();
        self.matrices.insert(name.clone());
        self.add(name, shape);
    }

    /// Weight and bias of a linear layer.
    pub fn linear(&mut self, name: &str, input: usize, output: usize) {
        self.matrix(format!("{name}.weight"), &[output, input]);
        self.add(format!("{name}.bias"), &[output]);
    }

    /// The `[out, in, width]` weight of a convolution that is made as a product with the rows of
    /// each window side by side.
    pub fn windows(&mut self, name: &str, shape: [usize; 3]) {
        self.matrix(format!("{name}.weight"), &shape);
    }

    /// Weight and bias of a layer norm.
    pub fn norm(&mut self, name: &str, size: usize) {
        self.add(format!("{name}.weight"), &[size]);
        self.add(format!("{name}.bias"), &[size]);
    }

    /// Weight and bias of a 1-D convolution.
    pub fn conv(&mut self, name: &str, shape: [usize; 3]) {
        self.add(format!("{name}.weight"), &shape);
        self.add(format!("{name}.bias"), &shape[..1]);
    }
}

#[derive(Clone, Debug, Default)]
pub struct Weights(BTreeMap<String, (Vec<usize>, Vec<f32>)>);

impl Weights {
    pub fn insert(&mut self, name: &str, shape: Vec<usize>, data: Vec<f32>) -> Result<()> {
        ensure!(
            shape.iter().product::<usize>() == data.len(),
            "{name}: {} values for the shape {shape:?}",
            data.len()
        );
        self.0.insert(name.into(), (shape, data));
        Ok(())
    }

    /// Exactly the tensors of `manifest`: a missing, misshapen or unknown one is an error.
    /// Matrices of linear layers come out transposed, `[in, out]`, those of convolutions as
    /// `[width * in, out]`.
    pub fn take(mut self, manifest: &Manifest) -> Result<Self> {
        let mut out = Self::default();
        for (name, want) in &manifest.shapes {
            let found = self.0.remove(name);
            let (mut shape, mut data) = found.with_context(|| format!("no tensor {name}"))?;
            ensure!(shape == *want, "{name}: expected {want:?}, got {shape:?}");
            if manifest.matrices.contains(name) {
                let (output, input) = (shape[0], shape[1]);
                let width = shape.get(2).copied().unwrap_or(1);
                let from = data;
                data = Vec::with_capacity(from.len());
                for w in 0..width {
                    for i in 0..input {
                        data.extend((0..output).map(|o| from[(o * input + i) * width + w]));
                    }
                }
                shape = vec![width * input, output];
            }
            out.0.insert(name.clone(), (shape, data));
        }
        let extra: Vec<&String> = self.0.keys().take(4).collect();
        ensure!(
            extra.is_empty(),
            "{} tensors do not belong to this model, e.g. {extra:?}",
            self.0.len()
        );
        Ok(out)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.0.get(name).map(|(shape, _)| &shape[..])
    }

    /// A tensor the manifest has checked.
    pub(crate) fn get(&self, name: &str) -> &(Vec<usize>, Vec<f32>) {
        &self.0[name]
    }
}
