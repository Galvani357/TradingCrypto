"""
Backtesting Engine for testing trading strategies on historical data
Provides realistic simulation with commission, slippage, and market impact
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from decimal import Decimal
from datetime import datetime, timedelta
from collections import defaultdict
import json
from pathlib import Path

from strategies.base_strategy import BaseStrategy, Signal, Position
from utils.logger import setup_logger
from utils.performance_monitor import PerformanceMonitor


class Trade:
    """Represents a completed trade"""
    
    def __init__(self, entry_time: datetime, exit_time: datetime,
                 symbol: str, direction: str, entry_price: Decimal,
                 exit_price: Decimal, quantity: Decimal, commission: Decimal):
        self.entry_time = entry_time
        self.exit_time = exit_time
        self.symbol = symbol
        self.direction = direction
        self.entry_price = entry_price
        self.exit_price = exit_price
        self.quantity = quantity
        self.commission = commission
        
        # Calculate profit/loss
        if direction == 'long':
            self.pnl = (exit_price - entry_price) * quantity - commission
        else:  # short
            self.pnl = (entry_price - exit_price) * quantity - commission
        
        self.return_pct = float(self.pnl / (entry_price * quantity))
        self.duration = exit_time - entry_time


class BacktestEngine:
    """
    High-performance backtesting engine with realistic market simulation
    """
    
    def __init__(self, config: Dict):
        self.logger = setup_logger("BacktestEngine")
        self.config = config
        
        # Backtesting parameters
        self.initial_capital = Decimal(str(config.get('initial_capital', 10000)))
        self.commission_rate = Decimal(str(config.get('commission_rate', 0.001)))  # 0.1%
        self.slippage_rate = Decimal(str(config.get('slippage_rate', 0.0005)))  # 0.05%
        self.min_order_size = Decimal(str(config.get('min_order_size', 10)))  # $10 minimum
        
        # Risk management
        self.max_position_size = Decimal(str(config.get('max_position_size', 0.1)))  # 10% of capital
        self.max_positions = config.get('max_positions', 5)
        self.use_leverage = config.get('use_leverage', False)
        self.max_leverage = Decimal(str(config.get('max_leverage', 3)))
        
        # Performance tracking
        self.track_metrics = config.get('track_metrics', True)
        self.save_trades = config.get('save_trades', True)
        self.save_equity_curve = config.get('save_equity_curve', True)
        
        # Internal state
        self.reset()
        
    def reset(self):
        """Reset backtesting state"""
        self.capital = self.initial_capital
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[Dict] = []
        self.pending_signals: List[Signal] = []
        self.metrics: Dict = {}
        
        # Performance tracking
        self.peak_equity = self.initial_capital
        self.max_drawdown = Decimal('0')
        self.total_commission = Decimal('0')
        self.total_slippage = Decimal('0')
        
    def run_backtest(self, strategy: BaseStrategy, data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
                    start_date: Optional[datetime] = None, end_date: Optional[datetime] = None) -> Dict:
        """
        Run backtesting on historical data
        
        Args:
            strategy: Trading strategy instance
            data: Historical data (single DataFrame or dict of DataFrames by symbol)
            start_date: Optional start date for backtest
            end_date: Optional end date for backtest
            
        Returns:
            Dictionary with performance metrics and results
        """
        self.logger.info(f"Starting backtest for {strategy.__class__.__name__}")
        self.reset()
        
        # Prepare data
        if isinstance(data, pd.DataFrame):
            data = {'DEFAULT': data}
        
        # Apply date filters
        if start_date or end_date:
            filtered_data = {}
            for symbol, df in data.items():
                mask = pd.Series(True, index=df.index)
                if start_date:
                    mask &= df.index >= start_date
                if end_date:
                    mask &= df.index <= end_date
                filtered_data[symbol] = df[mask]
            data = filtered_data
        
        # Get all timestamps across all symbols
        all_timestamps = set()
        for df in data.values():
            all_timestamps.update(df.index)
        all_timestamps = sorted(all_timestamps)
        
        # Main backtesting loop
        for timestamp in all_timestamps:
            current_data = {}
            
            # Get data for current timestamp
            for symbol, df in data.items():
                if timestamp in df.index:
                    # Get data up to current timestamp
                    current_data[symbol] = df.loc[:timestamp]
            
            if not current_data:
                continue
            
            # Update positions with current prices
            self._update_positions(timestamp, current_data)
            
            # Check exit conditions for existing positions
            self._check_exits(strategy, timestamp, current_data)
            
            # Generate new signals
            self._process_signals(strategy, timestamp, current_data)
            
            # Execute pending orders
            self._execute_orders(timestamp, current_data)
            
            # Record equity
            self._record_equity(timestamp)
        
        # Close all remaining positions
        self._close_all_positions(all_timestamps[-1], data)
        
        # Calculate final metrics
        self.metrics = self._calculate_metrics()
        
        # Save results if configured
        if self.save_trades:
            self._save_trades()
        
        self.logger.info(f"Backtest completed. Total return: {self.metrics['total_return']:.2%}")
        
        return self.metrics
    
    def _update_positions(self, timestamp: datetime, current_data: Dict[str, pd.DataFrame]):
        """Update position values with current market prices"""
        for symbol, position in list(self.positions.items()):
            if symbol in current_data:
                current_price = Decimal(str(current_data[symbol]['close'].iloc[-1]))
                position.current_price = current_price
                
                # Update unrealized P&L
                if position.direction == 'long':
                    position.unrealized_pnl = (current_price - position.entry_price) * position.quantity
                else:  # short
                    position.unrealized_pnl = (position.entry_price - current_price) * position.quantity
    
    def _check_exits(self, strategy: BaseStrategy, timestamp: datetime, 
                    current_data: Dict[str, pd.DataFrame]):
        """Check exit conditions for all positions"""
        for symbol, position in list(self.positions.items()):
            if symbol not in current_data:
                continue
                
            df = current_data[symbol]
            current_price = Decimal(str(df['close'].iloc[-1]))
            
            # Check stop loss
            if position.stop_loss:
                if (position.direction == 'long' and current_price <= position.stop_loss) or \
                   (position.direction == 'short' and current_price >= position.stop_loss):
                    self._close_position(symbol, timestamp, position.stop_loss, 'stop_loss')
                    continue
            
            # Check take profit
            if position.take_profit:
                if (position.direction == 'long' and current_price >= position.take_profit) or \
                   (position.direction == 'short' and current_price <= position.take_profit):
                    self._close_position(symbol, timestamp, position.take_profit, 'take_profit')
                    continue
            
            # Check strategy exit conditions
            should_exit, reason = strategy.should_exit(position, df)
            if should_exit:
                self._close_position(symbol, timestamp, current_price, reason)
    
    def _process_signals(self, strategy: BaseStrategy, timestamp: datetime,
                        current_data: Dict[str, pd.DataFrame]):
        """Process new signals from strategy"""
        self.pending_signals.clear()
        
        for symbol, df in current_data.items():
            # Skip if already have position in this symbol
            if symbol in self.positions:
                continue
                
            # Skip if at position limit
            if len(self.positions) >= self.max_positions:
                continue
            
            # Get signal from strategy
            try:
                signal = strategy.analyze(symbol, '5m', df)  # Assuming 5m timeframe
                if signal:
                    signal.timestamp = timestamp
                    self.pending_signals.append(signal)
            except Exception as e:
                self.logger.error(f"Error processing signal for {symbol}: {e}")
    
    def _execute_orders(self, timestamp: datetime, current_data: Dict[str, pd.DataFrame]):
        """Execute pending orders with slippage and commission"""
        for signal in self.pending_signals:
            if signal.symbol not in current_data:
                continue
                
            # Check if we have enough capital
            position_size = self._calculate_position_size(signal)
            if position_size < self.min_order_size:
                self.logger.debug(f"Position size too small for {signal.symbol}: {position_size}")
                continue
            
            # Apply slippage
            df = current_data[signal.symbol]
            market_price = Decimal(str(df['close'].iloc[-1]))
            
            if signal.direction == 'long':
                entry_price = market_price * (Decimal('1') + self.slippage_rate)
            else:  # short
                entry_price = market_price * (Decimal('1') - self.slippage_rate)
            
            # Calculate quantity
            quantity = position_size / entry_price
            
            # Calculate commission
            commission = position_size * self.commission_rate
            
            # Check if we have enough capital including commission
            total_cost = position_size + commission
            if total_cost > self.capital:
                self.logger.debug(f"Insufficient capital for {signal.symbol}")
                continue
            
            # Create position
            position = Position(
                symbol=signal.symbol,
                direction=signal.direction,
                entry_price=entry_price,
                quantity=quantity,
                entry_time=timestamp,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                metadata=signal.metadata
            )
            
            # Update capital and positions
            self.capital -= total_cost
            self.total_commission += commission
            self.total_slippage += abs(entry_price - market_price) * quantity
            self.positions[signal.symbol] = position
            
            self.logger.info(
                f"Opened {signal.direction} position in {signal.symbol} "
                f"at {entry_price:.4f}, quantity: {quantity:.4f}"
            )
    
    def _close_position(self, symbol: str, timestamp: datetime, 
                       exit_price: Decimal, reason: str):
        """Close a position and record the trade"""
        position = self.positions.get(symbol)
        if not position:
            return
        
        # Apply slippage
        if position.direction == 'long':
            exit_price = exit_price * (Decimal('1') - self.slippage_rate)
        else:  # short
            exit_price = exit_price * (Decimal('1') + self.slippage_rate)
        
        # Calculate commission
        exit_value = exit_price * position.quantity
        commission = exit_value * self.commission_rate
        
        # Create trade record
        trade = Trade(
            entry_time=position.entry_time,
            exit_time=timestamp,
            symbol=symbol,
            direction=position.direction,
            entry_price=position.entry_price,
            exit_price=exit_price,
            quantity=position.quantity,
            commission=commission + (position.quantity * position.entry_price * self.commission_rate)
        )
        
        # Update capital
        if position.direction == 'long':
            self.capital += exit_value - commission
        else:  # short
            # Return initial margin + profit/loss
            initial_value = position.entry_price * position.quantity
            pnl = initial_value - exit_value
            self.capital += initial_value + pnl - commission
        
        self.total_commission += commission
        self.trades.append(trade)
        del self.positions[symbol]
        
        self.logger.info(
            f"Closed {position.direction} position in {symbol} "
            f"at {exit_price:.4f}, P&L: {trade.pnl:.2f} ({trade.return_pct:.2%}), "
            f"reason: {reason}"
        )
    
    def _close_all_positions(self, timestamp: datetime, data: Dict[str, pd.DataFrame]):
        """Close all remaining positions at end of backtest"""
        for symbol in list(self.positions.keys()):
            if symbol in data:
                last_price = Decimal(str(data[symbol]['close'].iloc[-1]))
                self._close_position(symbol, timestamp, last_price, 'backtest_end')
    
    def _calculate_position_size(self, signal: Signal) -> Decimal:
        """Calculate position size based on risk management rules"""
        # Base position size from confidence
        base_size = self.capital * self.max_position_size * Decimal(str(signal.confidence))
        
        # Adjust for risk if stop loss is set
        if signal.stop_loss and signal.entry_price:
            risk_per_share = abs(signal.entry_price - signal.stop_loss)
            max_risk = self.capital * Decimal('0.02')  # 2% risk per trade
            risk_based_size = max_risk / (risk_per_share / signal.entry_price)
            base_size = min(base_size, risk_based_size)
        
        # Apply leverage if enabled
        if self.use_leverage:
            base_size = min(base_size * self.max_leverage, self.capital * self.max_leverage)
        
        return base_size
    
    def _record_equity(self, timestamp: datetime):
        """Record current equity value"""
        # Calculate total equity
        total_equity = self.capital
        
        for position in self.positions.values():
            if position.direction == 'long':
                total_equity += position.current_price * position.quantity
            else:  # short
                initial_value = position.entry_price * position.quantity
                current_value = position.current_price * position.quantity
                total_equity += initial_value + (initial_value - current_value)
        
        # Update peak and drawdown
        if total_equity > self.peak_equity:
            self.peak_equity = total_equity
        
        drawdown = (self.peak_equity - total_equity) / self.peak_equity
        if drawdown > self.max_drawdown:
            self.max_drawdown = drawdown
        
        # Record equity curve point
        self.equity_curve.append({
            'timestamp': timestamp,
            'equity': float(total_equity),
            'cash': float(self.capital),
            'positions_value': float(total_equity - self.capital),
            'drawdown': float(drawdown),
            'num_positions': len(self.positions)
        })
    
    def _calculate_metrics(self) -> Dict:
        """Calculate comprehensive performance metrics"""
        if not self.trades:
            return {
                'total_return': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'win_rate': 0.0,
                'profit_factor': 0.0,
                'total_trades': 0,
                'avg_trade_return': 0.0,
                'calmar_ratio': 0.0
            }
        
        # Basic metrics
        final_equity = Decimal(str(self.equity_curve[-1]['equity'])) if self.equity_curve else self.capital
        total_return = float((final_equity - self.initial_capital) / self.initial_capital)
        
        # Trade statistics
        returns = [trade.return_pct for trade in self.trades]
        winning_trades = [t for t in self.trades if t.pnl > 0]
        losing_trades = [t for t in self.trades if t.pnl < 0]
        
        win_rate = len(winning_trades) / len(self.trades)
        
        # Profit factor
        gross_profit = sum(t.pnl for t in winning_trades) if winning_trades else Decimal('0')
        gross_loss = abs(sum(t.pnl for t in losing_trades)) if losing_trades else Decimal('1')
        profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else 0.0
        
        # Risk metrics
        if len(returns) > 1:
            returns_series = pd.Series(returns)
            sharpe_ratio = self._calculate_sharpe_ratio(returns_series)
            sortino_ratio = self._calculate_sortino_ratio(returns_series)
        else:
            sharpe_ratio = 0.0
            sortino_ratio = 0.0
        
        # Calmar ratio
        calmar_ratio = total_return / float(self.max_drawdown) if self.max_drawdown > 0 else 0.0
        
        # Additional metrics
        avg_win = float(sum(t.pnl for t in winning_trades) / len(winning_trades)) if winning_trades else 0.0
        avg_loss = float(sum(t.pnl for t in losing_trades) / len(losing_trades)) if losing_trades else 0.0
        
        # Duration metrics
        avg_duration = sum(t.duration.total_seconds() for t in self.trades) / len(self.trades) / 3600  # hours
        
        metrics = {
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': float(self.max_drawdown),
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'total_trades': len(self.trades),
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'avg_trade_return': np.mean(returns),
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'largest_win': float(max(t.pnl for t in self.trades)),
            'largest_loss': float(min(t.pnl for t in self.trades)),
            'calmar_ratio': calmar_ratio,
            'total_commission': float(self.total_commission),
            'total_slippage': float(self.total_slippage),
            'avg_trade_duration': avg_duration,
            'final_equity': float(final_equity),
            'equity_curve': self.equity_curve if self.save_equity_curve else None,
            'trades': [self._trade_to_dict(t) for t in self.trades] if self.save_trades else None
        }
        
        return metrics
    
    def _calculate_sharpe_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio (annualized)"""
        if len(returns) < 2:
            return 0.0
            
        # Assume daily returns
        periods_per_year = 252
        
        excess_returns = returns - risk_free_rate / periods_per_year
        
        if excess_returns.std() == 0:
            return 0.0
            
        sharpe = excess_returns.mean() / excess_returns.std()
        
        # Annualize
        return float(sharpe * np.sqrt(periods_per_year))
    
    def _calculate_sortino_ratio(self, returns: pd.Series, risk_free_rate: float = 0.02) -> float:
        """Calculate Sortino ratio (annualized)"""
        if len(returns) < 2:
            return 0.0
            
        # Assume daily returns
        periods_per_year = 252
        
        excess_returns = returns - risk_free_rate / periods_per_year
        downside_returns = excess_returns[excess_returns < 0]
        
        if len(downside_returns) == 0 or downside_returns.std() == 0:
            return 0.0
            
        sortino = excess_returns.mean() / downside_returns.std()
        
        # Annualize
        return float(sortino * np.sqrt(periods_per_year))
    
    def _trade_to_dict(self, trade: Trade) -> Dict:
        """Convert Trade object to dictionary"""
        return {
            'entry_time': trade.entry_time.isoformat(),
            'exit_time': trade.exit_time.isoformat(),
            'symbol': trade.symbol,
            'direction': trade.direction,
            'entry_price': float(trade.entry_price),
            'exit_price': float(trade.exit_price),
            'quantity': float(trade.quantity),
            'pnl': float(trade.pnl),
            'return_pct': trade.return_pct,
            'commission': float(trade.commission),
            'duration_hours': trade.duration.total_seconds() / 3600
        }
    
    def _save_trades(self):
        """Save trade history to file"""
        output_dir = Path('./backtest_results')
        output_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = output_dir / f'trades_{timestamp}.json'
        
        trades_data = [self._trade_to_dict(t) for t in self.trades]
        
        with open(filename, 'w') as f:
            json.dump(trades_data, f, indent=2)
        
        self.logger.info(f"Trades saved to {filename}")
    
    def plot_results(self, save_path: Optional[str] = None):
        """Plot backtesting results"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.dates as mdates
            
            if not self.equity_curve:
                self.logger.warning("No equity curve data to plot")
                return
            
            # Prepare data
            df = pd.DataFrame(self.equity_curve)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)
            
            # Create figure with subplots
            fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
            
            # Equity curve
            axes[0].plot(df.index, df['equity'], label='Total Equity', linewidth=2)
            axes[0].plot(df.index, df['cash'], label='Cash', alpha=0.7)
            axes[0].fill_between(df.index, df['cash'], df['equity'], alpha=0.3)
            axes[0].set_ylabel('Value ($)')
            axes[0].set_title('Equity Curve')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Drawdown
            axes[1].fill_between(df.index, 0, -df['drawdown'] * 100, color='red', alpha=0.5)
            axes[1].set_ylabel('Drawdown (%)')
            axes[1].set_title('Drawdown')
            axes[1].grid(True, alpha=0.3)
            
            # Number of positions
            axes[2].plot(df.index, df['num_positions'], drawstyle='steps-post')
            axes[2].set_ylabel('Open Positions')
            axes[2].set_xlabel('Date')
            axes[2].set_title('Number of Open Positions')
            axes[2].grid(True, alpha=0.3)
            
            # Format x-axis
            for ax in axes:
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
                ax.xaxis.set_major_locator(mdates.MonthLocator())
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                self.logger.info(f"Results plot saved to {save_path}")
            else:
                plt.show()
                
        except ImportError:
            self.logger.warning("Matplotlib not installed. Cannot plot results.")
