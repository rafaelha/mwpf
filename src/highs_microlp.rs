//! The subset of the `highs` wrapper that the float LP relaxer optimizer uses,
//! solved by the pure-Rust `microlp` simplex instead of the HiGHS C++ library,
//! which needs CMake and a C++ toolchain natively and does not build for
//! wasm32-unknown-unknown at all. One solver keeps both engines in agreement.

use std::ops::{Bound, RangeBounds};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sense {
    Maximise,
    Minimise,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HighsModelStatus {
    Optimal,
    Infeasible,
    Unbounded,
    SolveError,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Col(usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Row(usize);

fn bounds(range: &impl RangeBounds<f64>) -> (f64, f64) {
    let low = match range.start_bound() {
        Bound::Included(&v) | Bound::Excluded(&v) => v,
        Bound::Unbounded => f64::NEG_INFINITY,
    };
    let high = match range.end_bound() {
        Bound::Included(&v) | Bound::Excluded(&v) => v,
        Bound::Unbounded => f64::INFINITY,
    };
    (low, high)
}

/// Only `RowProblem::default().optimise(sense)` is used: it starts an empty model.
#[derive(Debug, Default)]
pub struct RowProblem;

impl RowProblem {
    pub fn optimise(self, sense: Sense) -> Model {
        Model {
            sense,
            cols: Vec::new(),
            rows: Vec::new(),
        }
    }
}

#[derive(Debug)]
pub struct Model {
    sense: Sense,
    /// (cost, low, high)
    cols: Vec<(f64, f64, f64)>,
    /// (low, high, factors)
    rows: Vec<(f64, f64, Vec<(Col, f64)>)>,
}

impl Model {
    /// HiGHS tuning options (threads, parallelism) have no microlp equivalent.
    pub fn set_option<STR, V>(&mut self, _option: STR, _value: V) {}

    pub fn add_col(
        &mut self,
        cost: f64,
        range: impl RangeBounds<f64>,
        row_factors: impl IntoIterator<Item = (Row, f64)>,
    ) -> Col {
        assert!(
            row_factors.into_iter().next().is_none(),
            "columns are added before the rows that use them"
        );
        let (low, high) = bounds(&range);
        self.cols.push((cost, low, high));
        Col(self.cols.len() - 1)
    }

    pub fn add_row(&mut self, range: impl RangeBounds<f64>, row_factors: impl IntoIterator<Item = (Col, f64)>) -> Row {
        let (low, high) = bounds(&range);
        self.rows.push((low, high, row_factors.into_iter().collect()));
        Row(self.rows.len() - 1)
    }

    pub fn solve(self) -> SolvedModel {
        let direction = match self.sense {
            Sense::Maximise => microlp::OptimizationDirection::Maximize,
            Sense::Minimise => microlp::OptimizationDirection::Minimize,
        };
        let mut problem = microlp::Problem::new(direction);
        let vars: Vec<microlp::Variable> = self
            .cols
            .iter()
            .map(|&(cost, low, high)| problem.add_var(cost, (low, high)))
            .collect();
        for (low, high, factors) in &self.rows {
            let expr: Vec<(microlp::Variable, f64)> = factors.iter().map(|&(Col(c), f)| (vars[c], f)).collect();
            if high.is_finite() {
                problem.add_constraint(expr.as_slice(), microlp::ComparisonOp::Le, *high);
            }
            if low.is_finite() {
                problem.add_constraint(expr.as_slice(), microlp::ComparisonOp::Ge, *low);
            }
        }
        match problem.solve() {
            Ok(solution) => SolvedModel {
                status: HighsModelStatus::Optimal,
                columns: vars.iter().map(|&var| solution[var]).collect(),
            },
            Err(microlp::Error::Infeasible) => SolvedModel::failed(HighsModelStatus::Infeasible),
            Err(microlp::Error::Unbounded) => SolvedModel::failed(HighsModelStatus::Unbounded),
            Err(_) => SolvedModel::failed(HighsModelStatus::SolveError),
        }
    }
}

#[derive(Debug)]
pub struct SolvedModel {
    status: HighsModelStatus,
    columns: Vec<f64>,
}

impl SolvedModel {
    fn failed(status: HighsModelStatus) -> Self {
        Self {
            status,
            columns: Vec::new(),
        }
    }

    pub fn status(&self) -> HighsModelStatus {
        self.status
    }

    pub fn get_solution(&self) -> Solution {
        Solution {
            columns: self.columns.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Solution {
    columns: Vec<f64>,
}

impl Solution {
    pub fn columns(&self) -> &[f64] {
        &self.columns
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_a_small_maximisation() {
        // max x - y  s.t.  -x + y <= 1,  x - y <= 2,  x, y >= 0
        let mut model = RowProblem::default().optimise(Sense::Maximise);
        let x = model.add_col(1.0, 0.0.., []);
        let y = model.add_col(-1.0, 0.0.., []);
        model.add_row(..1.0, [(x, -1.0), (y, 1.0)]);
        model.add_row(..=2.0, [(x, 1.0), (y, -1.0)]);
        let solved = model.solve();
        assert_eq!(solved.status(), HighsModelStatus::Optimal);
        let cols = solved.get_solution().columns().to_vec();
        assert!((cols[0] - cols[1] - 2.0).abs() < 1e-9);
    }
}
