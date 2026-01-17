"""
Hyperparameter optimization module using Optuna
Optimizes strategy parameters for maximum performance
"""

import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
import numpy as np
import pandas as pd
from typing import Dict, List, Callable, Any, Optional, Tuple
from datetime import datetime, timedelta
import json
from pathlib import Path
import concurrent.futures
from functools import partial

from utils.logger import setup_logger
from utils.performance_monitor import PerformanceMonitor


class HyperparameterOptimizer:
    """
    Bayesian hyperparameter optimization for trading strategies
    Uses Optuna for efficient parameter search
    """
    
    def __init__(self, config: Dict):
        self.logger = setup_logger("HyperparameterOptimizer")
        self.config = config
        
        # Optimization settings
        self.n_trials = config.get('n_trials', 100)
        self.n_jobs = config.get('n_jobs', -1)  # -1 for all CPU cores
        self.timeout = config.get('timeout', 3600)  # 1 hour default
        self.direction = config.get('direction', 'maximize')  # maximize returns
        
        # Sampler and pruner settings
        self.sampler_seed = config.get('sampler_seed', 42)
        self.pruner_n_startup_trials = config.get('pruner_n_startup_trials', 5)
        self.pruner_n_warmup_steps = config.get('pruner_n_warmup_steps', 10)
        
        # Performance metrics to optimize
        self.optimize_metric = config.get('optimize_metric', 'sharpe_ratio')
        self.min_trades = config.get('min_trades', 30)
        
        # Storage
        self.study_name = config.get('study_name', f'trading_opt_{datetime.now():%Y%m%d_%H%M%S}')
        self.storage = config.get('storage', f'sqlite:///./optimization/{self.study_name}.db')
        Path('./optimization').mkdir(exist_ok=True)
        
        # Results tracking
        self.best_params: Optional[Dict] = None
        self.best_value: Optional[float] = None
        self.optimization_history: List[Dict] = []
        
    def optimize_strategy(self, 
                         strategy_class: type,
                         parameter_space: Dict[str, Dict],
                         training_data: pd.DataFrame,
                         validation_data: Optional[pd.DataFrame] = None) -> Dict:
        """
        Optimize strategy parameters using Bayesian optimization
        
        Args:
            strategy_class: Strategy class to optimize
            parameter_space: Dictionary defining parameter search space
            training_data: Historical data for backtesting
            validation_data: Optional validation data for out-of-sample testing
            
        Returns:
            Dictionary with best parameters and performance metrics
        """
        self.logger.info(f"Starting optimization for {strategy_class.__name__}")
        
        # Create objective function
        objective = partial(
            self._objective_function,
            strategy_class=strategy_class,
            parameter_space=parameter_space,
            training_data=training_data,
            validation_data=validation_data
        )
        
        # Create study
        sampler = TPESampler(seed=self.sampler_seed)
        pruner = MedianPruner(
            n_startup_trials=self.pruner_n_startup_trials,
            n_warmup_steps=self.pruner_n_warmup_steps
        )
        
        study = optuna.create_study(
            study_name=self.study_name,
            direction=self.direction,
            sampler=sampler,
            pruner=pruner,
            storage=self.storage,
            load_if_exists=True
        )
        
        # Add callbacks
        study.optimize(
            objective,
            n_trials=self.n_trials,
            timeout=self.timeout,
            n_jobs=self.n_jobs if self.n_jobs != -1 else None,
            callbacks=[self._optimization_callback]
        )
        
        # Get best parameters
        self.best_params = study.best_params
        self.best_value = study.best_value
        
        # Analyze results
        results = self._analyze_results(study)
        
        # Save results
        self._save_results(results)
        
        return results
    
    def _objective_function(self,
                           trial: optuna.Trial,
                           strategy_class: type,
                           parameter_space: Dict[str, Dict],
                           training_data: pd.DataFrame,
                           validation_data: Optional[pd.DataFrame]) -> float:
        """Objective function for optimization"""
        # Sample parameters
        params = {}
        for param_name, param_config in parameter_space.items():
            param_type = param_config['type']
            
            if param_type == 'float':
                params[param_name] = trial.suggest_float(
                    param_name,
                    param_config['low'],
                    param_config['high'],
                    step=param_config.get('step'),
                    log=param_config.get('log', False)
                )
            elif param_type == 'int':
                params[param_name] = trial.suggest_int(
                    param_name,
                    param_config['low'],
                    param_config['high'],
                    step=param_config.get('step', 1),
                    log=param_config.get('log', False)
                )
            elif param_type == 'categorical':
                params[param_name] = trial.suggest_categorical(
                    param_name,
                    param_config['choices']
                )
        
        try:
            # Run backtest with parameters
            performance = self._run_backtest(
                strategy_class,
                params,
                training_data,
                validation_data
            )
            
            # Check minimum trades requirement
            if performance['total_trades'] < self.min_trades:
                return float('-inf') if self.direction == 'maximize' else float('inf')
            
            # Return optimization metric
            return performance[self.optimize_metric]
            
        except Exception as e:
            self.logger.error(f"Error in trial {trial.number}: {e}")
            return float('-inf') if self.direction == 'maximize' else float('inf')
    
    def _run_backtest(self,
                     strategy_class: type,
                     params: Dict,
                     training_data: pd.DataFrame,
                     validation_data: Optional[pd.DataFrame]) -> Dict:
        """Run backtest with given parameters"""
        # This is a simplified backtest - in production, use full backtesting engine
        from backtesting.backtest_engine import BacktestEngine
        
        # Merge params with base config
        strategy_config = self.config.copy()
        strategy_config.update(params)
        
        # Initialize strategy
        strategy = strategy_class(strategy_config)
        
        # Run backtest
        backtest = BacktestEngine(strategy_config)
        results = backtest.run_backtest(
            strategy=strategy,
            data=training_data,
            initial_capital=10000,
            commission=0.001
        )
        
        # Calculate performance metrics
        performance = {
            'total_return': results['total_return'],
            'sharpe_ratio': results['sharpe_ratio'],
            'max_drawdown': results['max_drawdown'],
            'win_rate': results['win_rate'],
            'profit_factor': results['profit_factor'],
            'total_trades': results['total_trades'],
            'avg_trade_return': results['avg_trade_return'],
            'calmar_ratio': results['calmar_ratio']
        }
        
        # Run validation if provided
        if validation_data is not None:
            val_results = backtest.run_backtest(
                strategy=strategy,
                data=validation_data,
                initial_capital=10000,
                commission=0.001
            )
            
            # Add validation metrics
            performance['val_total_return'] = val_results['total_return']
            performance['val_sharpe_ratio'] = val_results['sharpe_ratio']
            performance['val_max_drawdown'] = val_results['max_drawdown']
            
            # Check for overfitting
            overfit_penalty = abs(
                performance['sharpe_ratio'] - performance['val_sharpe_ratio']
            ) * 0.5
            performance['sharpe_ratio'] -= overfit_penalty
        
        return performance
    
    def _optimization_callback(self, study: optuna.Study, trial: optuna.FrozenTrial):
        """Callback function called after each trial"""
        self.optimization_history.append({
            'trial': trial.number,
            'value': trial.value,
            'params': trial.params,
            'datetime': trial.datetime_complete
        })
        
        if trial.number % 10 == 0:
            self.logger.info(
                f"Trial {trial.number}: "
                f"{self.optimize_metric}={trial.value:.4f}, "
                f"Best so far: {study.best_value:.4f}"
            )
    
    def _analyze_results(self, study: optuna.Study) -> Dict:
        """Analyze optimization results"""
        results = {
            'best_params': study.best_params,
            'best_value': study.best_value,
            'n_trials': len(study.trials),
            'optimization_history': self.optimization_history
        }
        
        # Parameter importance
        try:
            importance = optuna.importance.get_param_importances(study)
            results['param_importance'] = importance
        except:
            results['param_importance'] = {}
        
        # Parameter correlations
        params_df = pd.DataFrame([t.params for t in study.trials])
        values = [t.value for t in study.trials if t.value is not None]
        
        if len(values) > 10:
            correlations = {}
            for param in params_df.columns:
                if params_df[param].dtype in [np.float64, np.int64]:
                    corr = np.corrcoef(params_df[param].fillna(0), values[:len(params_df)])[0, 1]
                    correlations[param] = corr
            results['param_correlations'] = correlations
        
        # Best trials
        best_trials = sorted(
            study.trials,
            key=lambda t: t.value if t.value is not None else float('-inf'),
            reverse=(self.direction == 'maximize')
        )[:10]
        
        results['top_10_trials'] = [
            {
                'trial': t.number,
                'value': t.value,
                'params': t.params
            }
            for t in best_trials
        ]
        
        # Convergence analysis
        results['convergence'] = self._analyze_convergence(study)
        
        return results
    
    def _analyze_convergence(self, study: optuna.Study) -> Dict:
        """Analyze optimization convergence"""
        values = [t.value for t in study.trials if t.value is not None]
        
        if len(values) < 10:
            return {'converged': False, 'reason': 'insufficient_trials'}
        
        # Calculate moving average of best values
        window = min(20, len(values) // 5)
        best_values = []
        
        for i in range(len(values)):
            if self.direction == 'maximize':
                best_values.append(max(values[:i+1]))
            else:
                best_values.append(min(values[:i+1]))
        
        # Check if improvement has plateaued
        recent_best = best_values[-window:]
        improvement = abs(recent_best[-1] - recent_best[0]) / abs(recent_best[0])
        
        converged = improvement < 0.01  # Less than 1% improvement
        
        return {
            'converged': converged,
            'improvement_rate': improvement,
            'best_value_history': best_values,
            'trials_since_improvement': self._trials_since_improvement(best_values)
        }
    
    def _trials_since_improvement(self, best_values: List[float]) -> int:
        """Count trials since last improvement"""
        if len(best_values) < 2:
            return 0
        
        current_best = best_values[-1]
        for i in range(len(best_values) - 2, -1, -1):
            if self.direction == 'maximize':
                if best_values[i] < current_best:
                    return len(best_values) - i - 1
            else:
                if best_values[i] > current_best:
                    return len(best_values) - i - 1
        
        return len(best_values) - 1
    
    def _save_results(self, results: Dict):
        """Save optimization results"""
        output_dir = Path('./optimization/results')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save detailed results
        results_file = output_dir / f'{self.study_name}_results_{timestamp}.json'
        with open(results_file, 'w') as f:
            # Convert non-serializable objects
            serializable_results = {
                'best_params': results['best_params'],
                'best_value': float(results['best_value']),
                'n_trials': results['n_trials'],
                'param_importance': results['param_importance'],
                'param_correlations': results.get('param_correlations', {}),
                'top_10_trials': results['top_10_trials'],
                'convergence': results['convergence']
            }
            json.dump(serializable_results, f, indent=2)
        
        # Save best parameters separately
        params_file = output_dir / f'{self.study_name}_best_params_{timestamp}.json'
        with open(params_file, 'w') as f:
            json.dump(results['best_params'], f, indent=2)
        
        self.logger.info(f"Results saved to {output_dir}")
    
    def grid_search(self,
                   strategy_class: type,
                   parameter_grid: Dict[str, List],
                   training_data: pd.DataFrame) -> Dict:
        """
        Alternative grid search for comparison with Bayesian optimization
        """
        from itertools import product
        
        self.logger.info("Starting grid search...")
        
        # Generate all parameter combinations
        param_names = list(parameter_grid.keys())
        param_values = list(parameter_grid.values())
        combinations = list(product(*param_values))
        
        self.logger.info(f"Testing {len(combinations)} parameter combinations")
        
        best_score = float('-inf') if self.direction == 'maximize' else float('inf')
        best_params = None
        results = []
        
        # Test each combination
        for i, values in enumerate(combinations):
            params = dict(zip(param_names, values))
            
            try:
                performance = self._run_backtest(
                    strategy_class,
                    params,
                    training_data,
                    None
                )
                
                score = performance[self.optimize_metric]
                results.append({
                    'params': params,
                    'score': score,
                    'performance': performance
                })
                
                # Update best
                if self.direction == 'maximize':
                    if score > best_score:
                        best_score = score
                        best_params = params
                else:
                    if score < best_score:
                        best_score = score
                        best_params = params
                
                if i % 10 == 0:
                    self.logger.info(
                        f"Progress: {i+1}/{len(combinations)}, "
                        f"Best {self.optimize_metric}: {best_score:.4f}"
                    )
                    
            except Exception as e:
                self.logger.error(f"Error with params {params}: {e}")
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_results': results
        }
    
    def analyze_sensitivity(self,
                          strategy_class: type,
                          base_params: Dict,
                          parameter_ranges: Dict[str, Tuple[float, float]],
                          training_data: pd.DataFrame,
                          n_samples: int = 20) -> Dict:
        """
        Analyze parameter sensitivity around optimal values
        """
        self.logger.info("Analyzing parameter sensitivity...")
        
        sensitivity_results = {}
        
        for param_name, (low, high) in parameter_ranges.items():
            values = np.linspace(low, high, n_samples)
            scores = []
            
            for value in values:
                # Update parameter
                test_params = base_params.copy()
                test_params[param_name] = float(value)
                
                try:
                    performance = self._run_backtest(
                        strategy_class,
                        test_params,
                        training_data,
                        None
                    )
                    scores.append(performance[self.optimize_metric])
                except:
                    scores.append(np.nan)
            
            # Calculate sensitivity metrics
            valid_scores = [s for s in scores if not np.isnan(s)]
            if valid_scores:
                sensitivity = np.std(valid_scores) / np.mean(valid_scores)
                optimal_idx = np.nanargmax(scores) if self.direction == 'maximize' else np.nanargmin(scores)
                
                sensitivity_results[param_name] = {
                    'values': values.tolist(),
                    'scores': scores,
                    'sensitivity': sensitivity,
                    'optimal_value': values[optimal_idx],
                    'optimal_score': scores[optimal_idx]
                }
        
        return sensitivity_results


class WalkForwardOptimizer:
    """
    Walk-forward optimization for robust parameter selection
    """
    
    def __init__(self, config: Dict):
        self.logger = setup_logger("WalkForwardOptimizer")
        self.config = config
        
        # Walk-forward settings
        self.training_period = config.get('training_period', 180)  # days
        self.test_period = config.get('test_period', 30)  # days
        self.step_size = config.get('step_size', 30)  # days
        self.min_training_size = config.get('min_training_size', 90)  # days
        
        # Optimization settings
        self.n_trials_per_window = config.get('n_trials_per_window', 50)
        self.optimizer_config = config.get('optimizer_config', {})
        
    def run_walk_forward(self,
                        strategy_class: type,
                        parameter_space: Dict[str, Dict],
                        data: pd.DataFrame) -> Dict:
        """
        Run walk-forward optimization
        """
        self.logger.info("Starting walk-forward optimization...")
        
        results = []
        windows = self._generate_windows(data)
        
        for i, (train_start, train_end, test_start, test_end) in enumerate(windows):
            self.logger.info(
                f"Window {i+1}/{len(windows)}: "
                f"Train: {train_start} to {train_end}, "
                f"Test: {test_start} to {test_end}"
            )
            
            # Split data
            train_data = data[train_start:train_end]
            test_data = data[test_start:test_end]
            
            # Optimize on training data
            optimizer = HyperparameterOptimizer(self.optimizer_config)
            optimizer.n_trials = self.n_trials_per_window
            
            opt_results = optimizer.optimize_strategy(
                strategy_class,
                parameter_space,
                train_data
            )
            
            # Test on out-of-sample data
            test_performance = optimizer._run_backtest(
                strategy_class,
                opt_results['best_params'],
                test_data,
                None
            )
            
            results.append({
                'window': i,
                'train_period': (train_start, train_end),
                'test_period': (test_start, test_end),
                'best_params': opt_results['best_params'],
                'train_performance': opt_results['best_value'],
                'test_performance': test_performance,
                'overfit_ratio': (
                    opt_results['best_value'] / test_performance['sharpe_ratio']
                    if test_performance['sharpe_ratio'] != 0 else np.inf
                )
            })
        
        # Analyze results
        analysis = self._analyze_walk_forward_results(results)
        
        return {
            'windows': results,
            'analysis': analysis,
            'recommended_params': analysis['stable_params']
        }
    
    def _generate_windows(self, data: pd.DataFrame) -> List[Tuple]:
        """Generate train/test windows for walk-forward analysis"""
        windows = []
        
        data_start = data.index[0]
        data_end = data.index[-1]
        
        current_pos = data_start + timedelta(days=self.min_training_size)
        
        while current_pos + timedelta(days=self.test_period) <= data_end:
            train_start = current_pos - timedelta(days=self.training_period)
            train_end = current_pos
            test_start = current_pos
            test_end = min(
                current_pos + timedelta(days=self.test_period),
                data_end
            )
            
            windows.append((train_start, train_end, test_start, test_end))
            current_pos += timedelta(days=self.step_size)
        
        return windows
    
    def _analyze_walk_forward_results(self, results: List[Dict]) -> Dict:
        """Analyze walk-forward optimization results"""
        # Extract test performance
        test_sharpes = [r['test_performance']['sharpe_ratio'] for r in results]
        test_returns = [r['test_performance']['total_return'] for r in results]
        overfit_ratios = [r['overfit_ratio'] for r in results if r['overfit_ratio'] != np.inf]
        
        # Find stable parameters
        all_params = [r['best_params'] for r in results]
        stable_params = {}
        
        for param_name in all_params[0].keys():
            values = [p[param_name] for p in all_params]
            
            if isinstance(values[0], (int, float)):
                # Use median for numerical parameters
                stable_params[param_name] = np.median(values)
            else:
                # Use mode for categorical parameters
                from collections import Counter
                counter = Counter(values)
                stable_params[param_name] = counter.most_common(1)[0][0]
        
        return {
            'avg_test_sharpe': np.mean(test_sharpes),
            'std_test_sharpe': np.std(test_sharpes),
            'avg_test_return': np.mean(test_returns),
            'avg_overfit_ratio': np.mean(overfit_ratios) if overfit_ratios else 0,
            'stable_params': stable_params,
            'parameter_stability': self._calculate_parameter_stability(all_params)
        }
    
    def _calculate_parameter_stability(self, all_params: List[Dict]) -> Dict:
        """Calculate how stable each parameter is across windows"""
        stability = {}
        
        for param_name in all_params[0].keys():
            values = [p[param_name] for p in all_params]
            
            if isinstance(values[0], (int, float)):
                # Coefficient of variation for numerical parameters
                cv = np.std(values) / np.mean(values) if np.mean(values) != 0 else np.inf
                stability[param_name] = 1 / (1 + cv)  # Convert to 0-1 scale
            else:
                # Entropy for categorical parameters
                from collections import Counter
                counter = Counter(values)
                probs = [count / len(values) for count in counter.values()]
                entropy = -sum(p * np.log(p) for p in probs if p > 0)
                max_entropy = np.log(len(counter))
                stability[param_name] = 1 - (entropy / max_entropy) if max_entropy > 0 else 1
        
        return stability
