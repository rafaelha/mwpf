//! Relaxer Optimizer
//!
//! It's possible that two (or more) positive relaxers are bouncing, and the actual growth
//! is exponentially smaller but never reaching the optimal. In this case, we need
//! this module to optimize the positive relaxers. This only takes effect when such bouncing
//! is detected, and remains minimum in all other cases to avoid reduce time complexity.
//!

use crate::invalid_subgraph::*;
use crate::relaxer::*;
use crate::util::*;

use std::sync::Arc;

use derivative::Derivative;
use num_traits::{Signed, Zero};

#[cfg(feature = "slp")]
use num_traits::One;
#[cfg(feature = "incr_lp")]
use parking_lot::Mutex;
#[cfg(feature = "incr_lp")]
use std::ops::Index;

#[cfg(all(feature = "incr_lp", feature = "highs"))]
pub struct IncrLPSolution {
    pub edge_constraints: FastIterMap<EdgeIndex, (Rational, FastIterSet<NodeIndex>)>,
    pub edge_row_map: FastIterMap<EdgeIndex, crate::highs::Row>,
    pub dv_col_map: FastIterMap<NodeIndex, crate::highs::Col>,
    pub solution: Option<crate::highs::SolvedModel>,
}

#[cfg(all(feature = "incr_lp", feature = "highs"))]
impl IncrLPSolution {
    pub fn constraints_len(&self) -> usize {
        self.edge_row_map.len() + self.dv_col_map.len()
    }
}

#[cfg(all(feature = "incr_lp", feature = "highs"))]
unsafe impl Send for IncrLPSolution {}

#[derive(Default, Debug)]
pub enum OptimizerResult {
    #[default]
    Init,
    Optimized,     // normal
    EarlyReturned, // early return when the result is positive
    Skipped,       // when the `should_optimize` check returns false
}

impl OptimizerResult {
    pub fn or(&mut self, other: Self) {
        match self {
            OptimizerResult::EarlyReturned => {}
            _ => match other {
                OptimizerResult::Init => {}
                OptimizerResult::EarlyReturned => {
                    *self = OptimizerResult::EarlyReturned;
                }
                OptimizerResult::Skipped => {
                    *self = OptimizerResult::Skipped;
                }
                _ => {}
            },
        }
    }
}

#[derive(Derivative)]
#[derivative(Default(new = "true"))]
pub struct RelaxerOptimizer {
    /// the set of existing relaxers
    relaxers: FastIterSet<Relaxer>,
}

#[derive(Derivative)]
#[derivative(Default(new = "true"))]
pub struct ConstraintLine {
    pub lhs: Vec<(Rational, String)>,
    pub rhs: Rational,
}

fn rational_to_str(value: &Rational) -> String {
    format!("{}/{}", value.numer(), value.denom())
}

impl std::fmt::Display for ConstraintLine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let lhs_str_vec: Vec<String> = self
            .lhs
            .iter()
            .enumerate()
            .map(|(idx, (coefficient, var))| {
                let mut coefficient_str = rational_to_str(coefficient) + var;
                if idx > 0 && !coefficient_str.starts_with('-') {
                    coefficient_str = "+".to_string() + &coefficient_str;
                }
                coefficient_str
            })
            .collect();
        f.write_str(&(lhs_str_vec.join(" ") + " <= " + &rational_to_str(&self.rhs)))
    }
}

impl RelaxerOptimizer {
    /// moves all relaxer from other to here, when merging clusters
    pub fn append(&mut self, other: &mut RelaxerOptimizer) {
        self.relaxers.append(&mut other.relaxers);
    }

    pub fn insert(&mut self, relaxer: Relaxer) {
        self.relaxers.insert(relaxer);
    }

    pub fn should_optimize(&self, relaxer: &Relaxer) -> bool {
        // avoid calling optimizer on simple growing relaxer
        if relaxer.get_direction().len() < 2 {
            return false;
        }
        // self.relaxers.contains(relaxer)
        true
    }

    #[cfg(not(feature = "float_lp"))]
    pub fn optimize(
        &mut self,
        relaxer: Relaxer,
        edge_slacks: FastIterMap<EdgeIndex, Rational>,
        mut dual_variables: FastIterMap<Arc<InvalidSubgraph>, Rational>,
    ) -> (Relaxer, bool) {
        for invalid_subgraph in relaxer.get_direction().keys() {
            if !dual_variables.contains_key(invalid_subgraph) {
                dual_variables.insert(invalid_subgraph.clone(), Rational::zero());
            }
        }
        // look at all existing invalid subgraphs and propose a best direction
        // each invalid subgraph corresponds to a variable
        // each edge_slack or dual_variable correspond to a constraint
        // the objective function is the summation of all dual variables
        let mut x_vars = vec![];
        let mut y_vars = vec![];
        let mut constraints = vec![];
        let mut invalid_subgraphs = Vec::with_capacity(dual_variables.len());
        let mut edge_contributor: FastIterMap<EdgeIndex, Vec<usize>> =
            edge_slacks.keys().map(|&edge_index| (edge_index, vec![])).collect();
        for (var_index, (invalid_subgraph, dual_variable)) in dual_variables.iter().enumerate() {
            // slp only allows >= 0 variables, make this adaption
            let var_x = format!("x{var_index}");
            let var_y = format!("y{var_index}");
            x_vars.push(var_x.clone());
            y_vars.push(var_y.clone());
            // constraint of the dual variable >= 0
            let mut constraint = ConstraintLine::new();
            constraint.lhs.push((-Rational::one(), var_x.clone()));
            constraint.lhs.push((Rational::one(), var_y.clone()));
            constraint.rhs = dual_variable.clone();
            constraints.push(constraint);
            invalid_subgraphs.push(invalid_subgraph);
            for &edge_index in invalid_subgraph.hair.iter() {
                edge_contributor.get_mut(&edge_index).unwrap().push(var_index);
            }
        }
        for (&edge_index, slack) in edge_slacks.iter() {
            // constraint of edge: sum(y_S) <= weight
            let mut constraint = ConstraintLine::new();
            for &var_index in edge_contributor[&edge_index].iter() {
                constraint.lhs.push((Rational::one(), x_vars[var_index].clone()));
                constraint.lhs.push((-Rational::one(), y_vars[var_index].clone()));
            }
            constraint.rhs = slack.clone();
            constraints.push(constraint);
        }
        let vars_line = "vars ".to_string()
            + &x_vars
                .iter()
                .chain(y_vars.iter())
                .map(|var| format!("{var}>=0"))
                .collect::<Vec<_>>()
                .join(", ");
        let max_line = "max ".to_string() + &x_vars.to_vec().join("+") + "-" + &y_vars.to_vec().join("-");
        let input = vars_line
            + "\n"
            + &max_line
            + "\n"
            + "subject to\n"
            + &constraints
                .iter()
                .map(|constraint| constraint.to_string())
                .collect::<Vec<_>>()
                .join(",\n");

        // println!("\n input:\n {}\n", input);

        let mut solver = crate::slp::Solver::<crate::slp::Ratio<crate::slp::BigInt>>::new(&input);
        let solution = solver.solve();
        let mut direction: FastIterMap<Arc<InvalidSubgraph>, Rational> = FastIterMap::new();
        match solution {
            crate::slp::Solution::Optimal(optimal_objective, model) => {
                if !optimal_objective.is_positive() {
                    return (relaxer, true);
                }
                for (var_index, (invalid_subgraph, _)) in dual_variables.into_iter().enumerate() {
                    let overall_growth = model[var_index].clone() - model[var_index + x_vars.len()].clone();
                    if !overall_growth.is_zero() {
                        // println!("overall_growth: {:?}", overall_growth);
                        direction.insert(invalid_subgraph, overall_growth);
                    }
                }
            }
            _ => unreachable!(),
        }
        self.relaxers.insert(relaxer);
        (Relaxer::new(direction), false)
    }

    #[cfg(feature = "float_lp")]
    // the same method, but with f64 weight
    pub fn optimize(
        &mut self,
        relaxer: Relaxer,
        edge_slacks: FastIterMap<EdgeIndex, Rational>,
        mut dual_variables: FastIterMap<Arc<InvalidSubgraph>, Rational>,
    ) -> (Relaxer, bool) {
        use crate::highs::{HighsModelStatus, RowProblem, Sense};
        use num_traits::ToPrimitive;

        use crate::ordered_float::OrderedFloat;

        for invalid_subgraph in relaxer.get_direction().keys() {
            if !dual_variables.contains_key(invalid_subgraph) {
                dual_variables.insert(invalid_subgraph.clone(), OrderedFloat::zero());
            }
        }

        let mut model = RowProblem::default().optimise(Sense::Maximise);
        model.set_option("parallel", "off");
        model.set_option("threads", 1);

        let mut x_vars = vec![];
        let mut y_vars = vec![];
        let mut invalid_subgraphs = Vec::with_capacity(dual_variables.len());
        let mut edge_contributor: FastIterMap<EdgeIndex, Vec<usize>> =
            edge_slacks.keys().map(|&edge_index| (edge_index, vec![])).collect();

        for (var_index, (invalid_subgraph, dual_variable)) in dual_variables.iter().enumerate() {
            // constraint of the dual variable >= 0
            let x = model.add_col(1.0, 0.0.., []);
            let y = model.add_col(-1.0, 0.0.., []);
            x_vars.push(x);
            y_vars.push(y);

            // constraint for xs ys <= dual_variable
            model.add_row(
                ..dual_variable.to_f64().unwrap(),
                [(x_vars[var_index], -1.0), (y_vars[var_index], 1.0)],
            );
            invalid_subgraphs.push(invalid_subgraph.clone());

            for &edge_index in invalid_subgraph.hair.iter() {
                edge_contributor.get_mut(&edge_index).unwrap().push(var_index);
            }
        }

        for (&edge_index, ref slack) in edge_slacks.iter() {
            let mut row_entries = vec![];
            for &var_index in edge_contributor[&edge_index].iter() {
                row_entries.push((x_vars[var_index], 1.0));
                row_entries.push((y_vars[var_index], -1.0));
            }

            // constraint of edge: sum(y_S) <= weight
            model.add_row(..=slack.to_f64().unwrap(), row_entries);
        }

        let solved = model.solve();

        let mut direction: FastIterMap<Arc<InvalidSubgraph>, OrderedFloat> = FastIterMap::new();
        if solved.status() == HighsModelStatus::Optimal {
            let solution = solved.get_solution();

            // calculate the objective function
            let mut res = OrderedFloat::new(0.0);
            let cols = solution.columns();
            for i in 0..x_vars.len() {
                res += OrderedFloat::new(cols[2 * i] - cols[2 * i + 1]);
            }

            // check positivity of the objective
            if !(res.is_positive()) {
                return (relaxer, true);
            }

            for (var_index, invalid_subgraph) in invalid_subgraphs.iter().enumerate() {
                let overall_growth = cols[2 * var_index] - cols[2 * var_index + 1];
                if !overall_growth.is_zero() {
                    direction.insert(invalid_subgraph.clone(), Rational::from(overall_growth));
                }
            }
        } else {
            println!("solved status: {:?}", solved.status());
            unreachable!();
        }

        self.relaxers.insert(relaxer);
        (Relaxer::new(direction), false)
    }

    #[cfg(all(feature = "float_lp", feature = "incr_lp"))]
    // the same method, but with f64 weight
    pub fn optimize_incr(
        &mut self,
        relaxer: Relaxer,
        edge_free_weights: FastIterMap<EdgeIndex, Rational>,
        dual_nodes: FastIterMap<NodeIndex, (Arc<InvalidSubgraph>, Rational)>,
        option_incr_lp_solution: &mut Option<Arc<Mutex<IncrLPSolution>>>,
    ) -> (Relaxer, bool) {
        use crate::highs::{HighsModelStatus, RowProblem, Sense};
        use num_traits::ToPrimitive;

        use crate::ordered_float::OrderedFloat;

        return match option_incr_lp_solution {
            Some(incr_lp_solution) => {
                let mut incr_lp_solution_ptr = incr_lp_solution.lock();
                let mut model: crate::highs::Model = incr_lp_solution_ptr.solution.take().unwrap().into();

                let mut edge_contributor: FastIterMap<EdgeIndex, (Rational, FastIterSet<NodeIndex>)> = edge_free_weights
                    .iter()
                    .map(|(&edge_index, edge_free_weight)| (edge_index, (edge_free_weight.clone(), FastIterSet::new())))
                    .collect();

                for (dual_node_index, (invalid_subgraph, _)) in dual_nodes.iter() {
                    for edge_index in invalid_subgraph.hair.iter() {
                        edge_contributor
                            .get_mut(&edge_index)
                            .unwrap()
                            .1
                            .insert(dual_node_index.clone());
                    }
                    if incr_lp_solution_ptr.dv_col_map.contains_key(dual_node_index) {
                        continue;
                    }
                    let col = model.add_col(1.0, 0.0.., []);

                    incr_lp_solution_ptr.dv_col_map.insert(dual_node_index.clone(), col);
                }

                let mut new_edges = FastIterSet::new();
                let mut update_deges_weight = FastIterSet::new();
                let mut update_edges_contributors = FastIterSet::new();

                // get difference between edges
                for (&edge_index, free_weight) in edge_free_weights.iter() {
                    match incr_lp_solution_ptr.edge_constraints.get(&edge_index) {
                        Some((_free_weight, _edge_contributors)) => {
                            if _free_weight != free_weight {
                                update_deges_weight.insert(edge_index.clone());
                            }
                            if _edge_contributors != &edge_contributor[&edge_index].1 {
                                update_edges_contributors.insert(edge_index.clone());
                            }
                        }
                        None => {
                            new_edges.insert(edge_index.clone());
                        }
                    }
                }

                for edge_index in new_edges.into_iter() {
                    let mut row_entries = vec![];
                    for var_index in edge_contributor[&edge_index].1.iter() {
                        row_entries.push((incr_lp_solution_ptr.dv_col_map[var_index], 1.0));
                    }

                    // constraint of edge: sum(y_S) <= weight
                    let row = model.add_row(..=edge_free_weights[&edge_index].to_f64().unwrap(), row_entries);
                    incr_lp_solution_ptr.edge_row_map.insert(edge_index, row);
                }

                for edge_index in update_deges_weight.into_iter() {
                    let row = incr_lp_solution_ptr.edge_row_map.get(&edge_index).unwrap();
                    model.change_row_bounds(*row, ..=edge_free_weights[&edge_index].to_f64().unwrap());
                }

                for edge_index in update_edges_contributors.into_iter() {
                    let row = incr_lp_solution_ptr.edge_row_map.get(&edge_index).unwrap();
                    let diff = edge_contributor[&edge_index]
                        .1
                        .difference(&incr_lp_solution_ptr.edge_constraints[&edge_index].1);
                    for invalid_subgraph in diff {
                        model.change_matrix_coefficient(*row, incr_lp_solution_ptr.dv_col_map[invalid_subgraph], 1.0)
                    }
                }

                let solved = model.solve();

                let mut direction: FastIterMap<Arc<InvalidSubgraph>, OrderedFloat> = FastIterMap::new();
                if solved.status() == HighsModelStatus::Optimal {
                    let solution = solved.get_solution();

                    // calculate the objective function
                    let new_dual_variable_sum = Rational::from(solution.columns().iter().sum::<f64>());

                    let delta: OrderedFloat =
                        new_dual_variable_sum - dual_nodes.values().map(|(_, grow_rate)| grow_rate).sum::<OrderedFloat>();

                    // check positivity of the objective
                    if !(delta.is_positive()) {
                        incr_lp_solution_ptr.solution = Some(solved);
                        return (relaxer, true);
                    }

                    for (node_index, (invalid_subgraph, dv)) in dual_nodes.iter() {
                        let overall_growth =
                            Rational::from(*solution.index(incr_lp_solution_ptr.dv_col_map[node_index])) - dv;
                        if !overall_growth.is_zero() {
                            direction.insert(invalid_subgraph.clone(), overall_growth);
                        }
                    }
                } else {
                    println!("solved status: {:?}", solved.status());
                    unreachable!();
                }

                incr_lp_solution_ptr.solution = Some(solved);
                incr_lp_solution_ptr.edge_constraints = edge_contributor;

                self.relaxers.insert(relaxer);
                (Relaxer::new(direction), false)
            }
            None => {
                let mut model = RowProblem::default().optimise(Sense::Maximise);
                model.set_option("parallel", "off");
                model.set_option("threads", 1);

                let mut edge_row_map: FastIterMap<EdgeIndex, crate::highs::Row> = FastIterMap::new();
                let mut dv_col_map: FastIterMap<NodeIndex, crate::highs::Col> = FastIterMap::new();

                let mut edge_contributor: FastIterMap<EdgeIndex, (Rational, FastIterSet<NodeIndex>)> = edge_free_weights
                    .iter()
                    .map(|(&edge_index, edge_free_weight)| (edge_index, (edge_free_weight.clone(), FastIterSet::new())))
                    .collect();

                for (dual_node_index, (invalid_subgraph, _)) in dual_nodes.iter() {
                    // constraint of the dual variable >= 0
                    let col = model.add_col(1.0, 0.0.., []);

                    dv_col_map.insert(dual_node_index.clone(), col);

                    for &edge_index in invalid_subgraph.hair.iter() {
                        edge_contributor
                            .get_mut(&edge_index)
                            .unwrap()
                            .1
                            .insert(dual_node_index.clone());
                    }
                }

                for (&edge_index, free_weight) in edge_free_weights.iter() {
                    let mut row_entries = vec![];
                    for var_index in edge_contributor[&edge_index].1.iter() {
                        row_entries.push((dv_col_map[var_index], 1.0));
                    }

                    // constraint of edge: sum(y_S) <= weight
                    let row = model.add_row(..=free_weight.to_f64().unwrap(), row_entries);
                    edge_row_map.insert(edge_index, row);
                }

                let solved = model.solve();

                let mut direction: FastIterMap<Arc<InvalidSubgraph>, OrderedFloat> = FastIterMap::new();
                if solved.status() == HighsModelStatus::Optimal {
                    let solution = solved.get_solution();

                    // calculate the objective function
                    let new_dual_variable_sum = Rational::from(solution.columns().iter().sum::<f64>());

                    let delta: OrderedFloat =
                        new_dual_variable_sum - dual_nodes.values().map(|(_, grow_rate)| grow_rate).sum::<OrderedFloat>();

                    // check positivity of the objective
                    if !(delta.is_positive()) {
                        return (relaxer, true);
                    }

                    for (node_index, (invalid_subgraph, dv)) in dual_nodes.iter() {
                        let overall_growth = Rational::from(*solution.index(dv_col_map[node_index])) - dv;
                        if !overall_growth.is_zero() {
                            direction.insert(invalid_subgraph.clone(), overall_growth);
                        }
                    }
                } else {
                    println!("solved status: {:?}", solved.status());
                    unreachable!();
                }

                *option_incr_lp_solution = Some(Arc::new(Mutex::new(IncrLPSolution {
                    edge_constraints: edge_contributor,
                    edge_row_map,
                    dv_col_map,
                    solution: Some(solved),
                })));

                self.relaxers.insert(relaxer);
                (Relaxer::new(direction), false)
            }
        };
    }
}

#[cfg(test)]
pub mod tests {
    // use super::*;

    // #[test]
    // fn relaxer_optimizer_simple() {
    //     // cargo test relaxer_optimizer_simple -- --nocapture
    //     let mut relaxer_optimizer = RelaxerOptimizer::new();
    // }

    #[cfg(feature = "slp")]
    #[test]
    fn lp_solver_simple() {
        use crate::slp::BigInt;
        use crate::util::Rational;

        // cargo test lp_solver_simple -- --nocapture
        // https://docs.rs/slp/latest/slp/
        let input = "
        vars x1>=0, y2>=0
        max 2x1+3y2
        subject to
            2x1 +  y2 <= 18,
            6x1 + 5y2 <= 60,
            2x1 + 5y2 <= 40
        ";
        let mut solver = crate::slp::Solver::<Rational>::new(input);
        let solution = solver.solve();
        assert_eq!(
            solution,
            crate::slp::Solution::Optimal(
                Rational::from_integer(BigInt::from(28)),
                vec![
                    Rational::from_integer(BigInt::from(5)),
                    Rational::from_integer(BigInt::from(6))
                ]
            )
        );
        match solution {
            crate::slp::Solution::Infeasible => println!("INFEASIBLE"),
            crate::slp::Solution::Unbounded => println!("UNBOUNDED"),
            crate::slp::Solution::Optimal(obj, model) => {
                println!("OPTIMAL {}", obj);
                print!("SOLUTION");
                for v in model {
                    print!(" {}", v);
                }
                println!();
            }
        }
    }
}
