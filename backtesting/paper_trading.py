"""
Paper Trading Engine - Real-time trading simulation without financial risk
Uses live market data but executes virtual trades
"""

import asyncio
from typing import Dict, List, Optional, Set, Union
from decimal import Decimal
from datetime import datetime, timedelta
import json
from pathlib import Path
from collections import defaultdict
import pandas as pd

from core.event_types import Event, EventType
from core.message_bus import MessageBus
from strategies.base_strategy import BaseStrategy, Signal, Position
from data_collection.realtime_data_collector import RealtimeDataCollector
from order_execution.order_executor import OrderExecutor
from utils.logger import setup_logger


class VirtualOrder:
    """Represents a virtual order in paper trading"""
    
    def __init__(self, order_id: str, symbol: str, side: str, 
                 order_type: str, quantity: Decimal, price: Optional[Decimal] = None):
        self.order_id = order_id
        self.symbol = symbol
        self.side = side  # 'buy' or 'sell'
        self.order_type = order_type  # 'market', 'limit', 'stop'
        self.quantity = quantity
        self.price = price
        self.status = 'pending'
        self.filled_quantity = Decimal('0')
        self.average_fill_price = Decimal('0')
        self.created_at = datetime.now()
        self.filled_at = None
        self.commission = Decimal('0')


class PaperTradingEngine:
    """
    Paper trading engine that simulates real trading conditions
    """
    
    def __init__(self, config: Dict, message_bus: MessageBus):
        self.logger = setup_logger("PaperTradingEngine")
        self.config = config
        self.message_bus = message_bus
        
        # Trading parameters
        self.initial_balance = Decimal(str(config.get('initial_balance', 10000)))
        self.commission_rate = Decimal(str(config.get('commission_rate', 0.001)))
        self.slippage_rate = Decimal(str(config.get('slippage_rate', 0.0005)))
        self.min_order_size = Decimal(str(config.get('min_order_size', 10)))
        
        # Risk management
        self.max_position_size = Decimal(str(config.get('max_position_size', 0.1)))
        self.max_open_positions = config.get('max_open_positions', 5)
        self.daily_loss_limit = Decimal(str(config.get('daily_loss_limit', 0.05)))  # 5%
        
        # Execution settings
        self.partial_fills = config.get('partial_fills', True)
        self.realistic_fills = config.get('realistic_fills', True)
        self.check_market_hours = config.get('check_market_hours', False)
        
        # State management
        self.balance = self.initial_balance
        self.positions: Dict[str, Position] = {}
        self.orders: Dict[str, VirtualOrder] = {}
        self.trades: List[Dict] = []
        self.daily_pnl = Decimal('0')
        self.total_pnl = Decimal('0')
        
        # Performance tracking
        self.equity_history: List[Dict] = []
        self.performance_metrics: Dict = {}
        self.last_equity_update = datetime.now()
        
        # Market data cache
        self.market_prices: Dict[str, Dict] = {}
        self.order_books: Dict[str, Dict] = {}
        
        # Initialize components
        self.strategies: Dict[str, BaseStrategy] = {}
        self.active_symbols: Set[str] = set()
        
        # Subscribe to events
        self._subscribe_to_events()
        
        # Persistence
        self.save_interval = config.get('save_interval', 300)  # 5 minutes
        self.last_save = datetime.now()
        self.state_file = Path(config.get('state_file', './paper_trading_state.json'))
        
        # Load previous state if exists
        self.load_state()
    
    def _subscribe_to_events(self):
        """Subscribe to relevant events"""
        self.message_bus.subscribe(EventType.MARKET_DATA, self._handle_market_data)
        self.message_bus.subscribe(EventType.SIGNAL, self._handle_signal)
        self.message_bus.subscribe(EventType.ORDER_BOOK, self._handle_order_book)
        self.message_bus.subscribe(EventType.STRATEGY_UPDATE, self._handle_strategy_update)
    
    async def start(self):
        """Start paper trading engine"""
        self.logger.info("Starting paper trading engine...")
        
        # Start background tasks
        asyncio.create_task(self._order_management_loop())
        asyncio.create_task(self._performance_tracking_loop())
        asyncio.create_task(self._state_persistence_loop())
        
        self.logger.info(f"Paper trading started with ${self.balance} initial balance")
    
    async def stop(self):
        """Stop paper trading engine"""
        self.logger.info("Stopping paper trading engine...")
        
        # Close all positions
        await self._close_all_positions()
        
        # Save final state
        self.save_state()
        
        # Generate final report
        self._generate_report()
        
        self.logger.info("Paper trading stopped")
    
    async def _handle_market_data(self, event: Event):
        """Handle incoming market data"""
        data = event.data
        symbol = data.get('symbol')
        
        if not symbol:
            return
        
        # Update market prices
        self.market_prices[symbol] = {
            'bid': Decimal(str(data.get('bid', 0))),
            'ask': Decimal(str(data.get('ask', 0))),
            'last': Decimal(str(data.get('last', 0))),
            'timestamp': data.get('timestamp', datetime.now())
        }
        
        # Update position values
        if symbol in self.positions:
            await self._update_position_value(symbol)
        
        # Check pending orders
        await self._check_pending_orders(symbol)
    
    async def _handle_signal(self, event: Event):
        """Handle trading signals from strategies"""
        signal = event.data
        
        if not isinstance(signal, Signal):
            self.logger.error("Invalid signal format")
            return
        
        # Validate signal
        if not self._validate_signal(signal):
            return
        
        # Risk checks
        if not self._check_risk_limits(signal):
            self.logger.warning(f"Signal rejected due to risk limits: {signal.symbol}")
            return
        
        # Create order
        order = await self._create_order_from_signal(signal)
        
        if order:
            self.orders[order.order_id] = order
            self.logger.info(
                f"Created {order.side} order for {order.symbol}: "
                f"{order.quantity} @ {order.price or 'market'}"
            )
    
    async def _handle_order_book(self, event: Event):
        """Handle order book updates"""
        data = event.data
        symbol = data.get('symbol')
        
        if symbol:
            self.order_books[symbol] = {
                'bids': data.get('bids', []),
                'asks': data.get('asks', []),
                'timestamp': data.get('timestamp', datetime.now())
            }
    
    async def _handle_strategy_update(self, event: Event):
        """Handle strategy updates"""
        data = event.data
        strategy_name = data.get('name')
        action = data.get('action')
        
        if action == 'register':
            strategy = data.get('strategy')
            if strategy:
                self.strategies[strategy_name] = strategy
                self.logger.info(f"Registered strategy: {strategy_name}")
        
        elif action == 'unregister':
            if strategy_name in self.strategies:
                del self.strategies[strategy_name]
                self.logger.info(f"Unregistered strategy: {strategy_name}")
    
    def _validate_signal(self, signal: Signal) -> bool:
        """Validate trading signal"""
        # Check if we already have a position
        if signal.symbol in self.positions:
            self.logger.debug(f"Already have position in {signal.symbol}")
            return False
        
        # Check position limit
        if len(self.positions) >= self.max_open_positions:
            self.logger.debug("Maximum positions reached")
            return False
        
        # Check minimum confidence
        min_confidence = self.config.get('min_signal_confidence', 0.6)
        if signal.confidence < min_confidence:
            self.logger.debug(f"Signal confidence too low: {signal.confidence}")
            return False
        
        return True
    
    def _check_risk_limits(self, signal: Signal) -> bool:
        """Check if signal passes risk management rules"""
        # Check daily loss limit
        if self.daily_pnl < -self.initial_balance * self.daily_loss_limit:
            self.logger.warning("Daily loss limit reached")
            return False
        
        # Calculate position size
        position_size = self._calculate_position_size(signal)
        
        # Check if we have enough balance
        required_balance = position_size * Decimal('1.1')  # 10% buffer
        if required_balance > self.balance:
            self.logger.debug(f"Insufficient balance for position: {required_balance} > {self.balance}")
            return False
        
        return True
    
    def _calculate_position_size(self, signal: Signal) -> Decimal:
        """Calculate position size based on signal and risk management"""
        # Base size from confidence and max position size
        base_size = self.balance * self.max_position_size * Decimal(str(signal.confidence))
        
        # Adjust for stop loss risk
        if signal.stop_loss and signal.entry_price:
            risk_per_unit = abs(signal.entry_price - signal.stop_loss)
            max_risk = self.balance * Decimal('0.02')  # 2% risk per trade
            
            if risk_per_unit > 0:
                risk_based_size = (max_risk * signal.entry_price) / risk_per_unit
                base_size = min(base_size, risk_based_size)
        
        return max(base_size, self.min_order_size)
    
    async def _create_order_from_signal(self, signal: Signal) -> Optional[VirtualOrder]:
        """Create virtual order from signal"""
        # Get current market price
        market_data = self.market_prices.get(signal.symbol)
        if not market_data:
            self.logger.error(f"No market data for {signal.symbol}")
            return None
        
        # Determine order side
        if signal.direction == 'long':
            side = 'buy'
            price = market_data['ask']
        else:
            side = 'sell'
            price = market_data['bid']
        
        # Calculate quantity
        position_size = self._calculate_position_size(signal)
        quantity = position_size / price
        
        # Create order
        order_id = f"PO_{datetime.now().strftime('%Y%m%d%H%M%S')}_{signal.symbol}"
        
        order = VirtualOrder(
            order_id=order_id,
            symbol=signal.symbol,
            side=side,
            order_type='market',  # Using market orders for simplicity
            quantity=quantity,
            price=price
        )
        
        # Store signal metadata
        order.signal = signal
        
        return order
    
    async def _order_management_loop(self):
        """Background task to manage orders"""
        while True:
            try:
                # Process pending orders
                for order_id, order in list(self.orders.items()):
                    if order.status == 'pending':
                        await self._process_order(order)
                
                # Check position stops
                for symbol, position in list(self.positions.items()):
                    await self._check_position_stops(position)
                
                await asyncio.sleep(1)  # Check every second
                
            except Exception as e:
                self.logger.error(f"Error in order management: {e}", exc_info=True)
                await asyncio.sleep(5)
    
    async def _process_order(self, order: VirtualOrder):
        """Process a pending order"""
        # Get current market data
        market_data = self.market_prices.get(order.symbol)
        if not market_data:
            return
        
        # Simulate order execution
        if order.order_type == 'market':
            # Apply slippage
            if order.side == 'buy':
                fill_price = market_data['ask'] * (Decimal('1') + self.slippage_rate)
            else:
                fill_price = market_data['bid'] * (Decimal('1') - self.slippage_rate)
            
            # Execute order
            await self._execute_order(order, fill_price, order.quantity)
    
    async def _execute_order(self, order: VirtualOrder, fill_price: Decimal, 
                           fill_quantity: Decimal):
        """Execute a virtual order"""
        # Calculate commission
        commission = fill_price * fill_quantity * self.commission_rate
        
        # Update balance
        total_cost = fill_price * fill_quantity + commission
        
        if order.side == 'buy':
            if total_cost > self.balance:
                self.logger.warning(f"Insufficient balance for order {order.order_id}")
                order.status = 'rejected'
                return
            
            self.balance -= total_cost
            
            # Create position
            position = Position(
                symbol=order.symbol,
                direction='long' if order.side == 'buy' else 'short',
                entry_price=fill_price,
                quantity=fill_quantity,
                entry_time=datetime.now(),
                stop_loss=order.signal.stop_loss if hasattr(order, 'signal') else None,
                take_profit=order.signal.take_profit if hasattr(order, 'signal') else None
            )
            
            self.positions[order.symbol] = position
            
        else:  # sell
            # Close position
            if order.symbol in self.positions:
                position = self.positions[order.symbol]
                pnl = self._calculate_position_pnl(position, fill_price)
                self.balance += fill_price * fill_quantity - commission + pnl
                
                # Record trade
                self._record_trade(position, fill_price, pnl, commission)
                
                # Remove position
                del self.positions[order.symbol]
        
        # Update order
        order.status = 'filled'
        order.filled_quantity = fill_quantity
        order.average_fill_price = fill_price
        order.filled_at = datetime.now()
        order.commission = commission
        
        self.logger.info(
            f"Order {order.order_id} filled: {order.side} {fill_quantity} "
            f"{order.symbol} @ {fill_price}, commission: {commission}"
        )
    
    async def _check_position_stops(self, position: Position):
        """Check stop loss and take profit for a position"""
        market_data = self.market_prices.get(position.symbol)
        if not market_data:
            return
        
        current_price = market_data['last']
        
        # Check stop loss
        if position.stop_loss:
            if (position.direction == 'long' and current_price <= position.stop_loss) or \
               (position.direction == 'short' and current_price >= position.stop_loss):
                await self._close_position(position.symbol, 'stop_loss')
                return
        
        # Check take profit
        if position.take_profit:
            if (position.direction == 'long' and current_price >= position.take_profit) or \
               (position.direction == 'short' and current_price <= position.take_profit):
                await self._close_position(position.symbol, 'take_profit')
    
    async def _close_position(self, symbol: str, reason: str):
        """Close a position"""
        position = self.positions.get(symbol)
        if not position:
            return
        
        # Create sell order
        order_id = f"PC_{datetime.now().strftime('%Y%m%d%H%M%S')}_{symbol}"
        
        order = VirtualOrder(
            order_id=order_id,
            symbol=symbol,
            side='sell' if position.direction == 'long' else 'buy',
            order_type='market',
            quantity=position.quantity
        )
        
        order.close_reason = reason
        self.orders[order_id] = order
        
        # Process immediately
        await self._process_order(order)
    
    async def _close_all_positions(self):
        """Close all open positions"""
        for symbol in list(self.positions.keys()):
            await self._close_position(symbol, 'shutdown')
    
    async def _update_position_value(self, symbol: str):
        """Update position value with current market price"""
        position = self.positions.get(symbol)
        if not position:
            return
        
        market_data = self.market_prices.get(symbol)
        if not market_data:
            return
        
        position.current_price = market_data['last']
        position.unrealized_pnl = self._calculate_position_pnl(position, market_data['last'])
    
    def _calculate_position_pnl(self, position: Position, current_price: Decimal) -> Decimal:
        """Calculate position P&L"""
        if position.direction == 'long':
            return (current_price - position.entry_price) * position.quantity
        else:  # short
            return (position.entry_price - current_price) * position.quantity
    
    def _record_trade(self, position: Position, exit_price: Decimal, 
                     pnl: Decimal, commission: Decimal):
        """Record completed trade"""
        trade = {
            'timestamp': datetime.now().isoformat(),
            'symbol': position.symbol,
            'direction': position.direction,
            'entry_time': position.entry_time.isoformat(),
            'exit_time': datetime.now().isoformat(),
            'entry_price': float(position.entry_price),
            'exit_price': float(exit_price),
            'quantity': float(position.quantity),
            'pnl': float(pnl),
            'commission': float(commission),
            'net_pnl': float(pnl - commission),
            'return_pct': float(pnl / (position.entry_price * position.quantity))
        }
        
        self.trades.append(trade)
        self.daily_pnl += pnl - commission
        self.total_pnl += pnl - commission
    
    async def _performance_tracking_loop(self):
        """Track performance metrics"""
        while True:
            try:
                # Calculate current equity
                equity = self.balance
                for position in self.positions.values():
                    if position.current_price:
                        equity += self._calculate_position_pnl(
                            position, position.current_price
                        )
                
                # Record equity
                self.equity_history.append({
                    'timestamp': datetime.now().isoformat(),
                    'equity': float(equity),
                    'balance': float(self.balance),
                    'positions': len(self.positions),
                    'daily_pnl': float(self.daily_pnl),
                    'total_pnl': float(self.total_pnl)
                })
                
                # Reset daily P&L at midnight
                if datetime.now().hour == 0 and datetime.now().minute == 0:
                    self.daily_pnl = Decimal('0')
                
                # Publish performance update
                await self.message_bus.publish(Event(
                    type=EventType.PERFORMANCE_UPDATE,
                    data={
                        'equity': float(equity),
                        'balance': float(self.balance),
                        'positions': len(self.positions),
                        'daily_pnl': float(self.daily_pnl),
                        'total_pnl': float(self.total_pnl),
                        'open_positions': {
                            symbol: {
                                'direction': pos.direction,
                                'entry_price': float(pos.entry_price),
                                'current_price': float(pos.current_price) if pos.current_price else None,
                                'quantity': float(pos.quantity),
                                'unrealized_pnl': float(pos.unrealized_pnl) if pos.unrealized_pnl else 0
                            }
                            for symbol, pos in self.positions.items()
                        }
                    }
                ))
                
                await asyncio.sleep(5)  # Update every 5 seconds
                
            except Exception as e:
                self.logger.error(f"Error in performance tracking: {e}", exc_info=True)
                await asyncio.sleep(10)
    
    async def _state_persistence_loop(self):
        """Periodically save state"""
        while True:
            try:
                await asyncio.sleep(self.save_interval)
                self.save_state()
            except Exception as e:
                self.logger.error(f"Error saving state: {e}", exc_info=True)
    
    def save_state(self):
        """Save current state to file"""
        state = {
            'balance': float(self.balance),
            'positions': {
                symbol: {
                    'direction': pos.direction,
                    'entry_price': float(pos.entry_price),
                    'quantity': float(pos.quantity),
                    'entry_time': pos.entry_time.isoformat(),
                    'stop_loss': float(pos.stop_loss) if pos.stop_loss else None,
                    'take_profit': float(pos.take_profit) if pos.take_profit else None
                }
                for symbol, pos in self.positions.items()
            },
            'trades': self.trades[-100:],  # Keep last 100 trades
            'daily_pnl': float(self.daily_pnl),
            'total_pnl': float(self.total_pnl),
            'last_save': datetime.now().isoformat()
        }
        
        self.state_file.parent.mkdir(exist_ok=True)
        with open(self.state_file, 'w') as f:
            json.dump(state, f, indent=2)
        
        self.logger.debug("State saved")
    
    def load_state(self):
        """Load previous state from file"""
        if not self.state_file.exists():
            return
        
        try:
            with open(self.state_file, 'r') as f:
                state = json.load(f)
            
            self.balance = Decimal(str(state['balance']))
            self.daily_pnl = Decimal(str(state['daily_pnl']))
            self.total_pnl = Decimal(str(state['total_pnl']))
            self.trades = state.get('trades', [])
            
            # Restore positions
            for symbol, pos_data in state.get('positions', {}).items():
                position = Position(
                    symbol=symbol,
                    direction=pos_data['direction'],
                    entry_price=Decimal(str(pos_data['entry_price'])),
                    quantity=Decimal(str(pos_data['quantity'])),
                    entry_time=datetime.fromisoformat(pos_data['entry_time']),
                    stop_loss=Decimal(str(pos_data['stop_loss'])) if pos_data.get('stop_loss') else None,
                    take_profit=Decimal(str(pos_data['take_profit'])) if pos_data.get('take_profit') else None
                )
                self.positions[symbol] = position
            
            self.logger.info(f"State loaded: Balance=${self.balance}, Positions={len(self.positions)}")
            
        except Exception as e:
            self.logger.error(f"Error loading state: {e}")
    
    def _generate_report(self):
        """Generate performance report"""
        if not self.trades:
            self.logger.info("No trades to report")
            return
        
        # Calculate metrics
        total_trades = len(self.trades)
        winning_trades = [t for t in self.trades if t['net_pnl'] > 0]
        losing_trades = [t for t in self.trades if t['net_pnl'] < 0]
        
        win_rate = len(winning_trades) / total_trades if total_trades > 0 else 0
        
        avg_win = sum(t['net_pnl'] for t in winning_trades) / len(winning_trades) if winning_trades else 0
        avg_loss = sum(t['net_pnl'] for t in losing_trades) / len(losing_trades) if losing_trades else 0
        
        profit_factor = abs(sum(t['net_pnl'] for t in winning_trades) / 
                          sum(t['net_pnl'] for t in losing_trades)) if losing_trades else 0
        
        # Generate report
        report = {
            'summary': {
                'initial_balance': float(self.initial_balance),
                'final_balance': float(self.balance),
                'total_pnl': float(self.total_pnl),
                'return_pct': float(self.total_pnl / self.initial_balance * 100),
                'total_trades': total_trades,
                'win_rate': win_rate,
                'profit_factor': profit_factor,
                'avg_win': avg_win,
                'avg_loss': avg_loss
            },
            'trades': self.trades,
            'equity_curve': self.equity_history
        }
        
        # Save report
        report_file = Path('./paper_trading_report.json')
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        self.logger.info(f"Performance report saved to {report_file}")
        self.logger.info(f"Summary: Total P&L: ${self.total_pnl:.2f} ({self.total_pnl/self.initial_balance*100:.2f}%), "
                        f"Win Rate: {win_rate:.2%}, Trades: {total_trades}")
    
    async def _check_pending_orders(self, symbol: str):
        """Check and process pending orders for a symbol"""
        # This method is called when new market data arrives
        # In a more sophisticated implementation, we would check limit orders,
        # stop orders, etc. against the current market prices
        pass
