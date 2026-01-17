"""
Breakout Volatility Strategy
Detects and trades volatility breakouts using Donchian Channels, ADX, and Volume Profile
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from decimal import Decimal
from datetime import datetime, timedelta

from strategies.base_strategy import BaseStrategy, Signal, Position
from strategies.technical_indicators import TechnicalIndicators
from utils.logger import setup_logger


class BreakoutVolatilityStrategy(BaseStrategy):
    """
    Advanced breakout strategy combining:
    - Donchian Channels for breakout detection
    - ADX for trend strength filtering
    - Volume Profile for confirmation
    - ATR-based stop loss and targets
    """
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.logger = setup_logger(f"{self.__class__.__name__}")
        
        # Strategy parameters
        self.donchian_period = config.get('donchian_period', 20)
        self.adx_period = config.get('adx_period', 14)
        self.adx_threshold = config.get('adx_threshold', 25)
        self.volume_multiplier = config.get('volume_multiplier', 1.5)
        self.atr_period = config.get('atr_period', 14)
        self.stop_loss_atr_mult = config.get('stop_loss_atr_mult', 2.0)
        self.take_profit_atr_mult = config.get('take_profit_atr_mult', 3.0)
        
        # Breakout confirmation parameters
        self.min_breakout_percent = config.get('min_breakout_percent', 0.5)
        self.lookback_volume_periods = config.get('lookback_volume_periods', 50)
        self.retest_tolerance = config.get('retest_tolerance', 0.002)  # 0.2%
        
        # Risk parameters
        self.max_position_size = Decimal(str(config.get('max_position_size', 0.1)))
        self.min_risk_reward = config.get('min_risk_reward', 1.5)
        
        # Technical indicators instance
        self.indicators = TechnicalIndicators()
        
        # Internal state
        self.volume_profile: Optional[Dict] = None
        self.recent_breakouts: List[Dict] = []
        self.false_breakout_tracker: Dict[str, int] = {}
        
    async def analyze(self, symbol: str, timeframe: str, data: pd.DataFrame) -> Optional[Signal]:
        """Analyze market data for breakout opportunities"""
        try:
            if len(data) < max(self.donchian_period, self.adx_period, self.lookback_volume_periods):
                return None
            
            # Calculate indicators
            indicators = await self._calculate_indicators(data)
            
            # Check for valid setup
            if not self._is_valid_setup(indicators):
                return None
            
            # Detect breakout
            breakout_signal = self._detect_breakout(indicators, data)
            if not breakout_signal:
                return None
            
            # Validate with volume profile
            if not self._validate_volume_profile(indicators, data, breakout_signal):
                return None
            
            # Calculate position parameters
            position_params = self._calculate_position_parameters(
                indicators, data, breakout_signal
            )
            
            # Create signal
            signal = Signal(
                symbol=symbol,
                timeframe=timeframe,
                direction=breakout_signal['direction'],
                entry_price=position_params['entry_price'],
                stop_loss=position_params['stop_loss'],
                take_profit=position_params['take_profit'],
                confidence=position_params['confidence'],
                strategy_name=self.__class__.__name__,
                metadata={
                    'breakout_type': breakout_signal['type'],
                    'donchian_high': float(indicators['donchian_high']),
                    'donchian_low': float(indicators['donchian_low']),
                    'adx': float(indicators['adx']),
                    'volume_ratio': float(indicators['volume_ratio']),
                    'atr': float(indicators['atr']),
                    'risk_reward': position_params['risk_reward']
                }
            )
            
            self.logger.info(
                f"Breakout signal generated for {symbol}: "
                f"{breakout_signal['type']} breakout, "
                f"confidence: {position_params['confidence']:.2%}"
            )
            
            return signal
            
        except Exception as e:
            self.logger.error(f"Error analyzing {symbol}: {e}", exc_info=True)
            return None
    
    async def _calculate_indicators(self, data: pd.DataFrame) -> Dict:
        """Calculate all required technical indicators"""
        # Donchian Channels
        donchian_high = data['high'].rolling(window=self.donchian_period).max()
        donchian_low = data['low'].rolling(window=self.donchian_period).min()
        donchian_mid = (donchian_high + donchian_low) / 2
        
        # ADX for trend strength
        adx = self.indicators.calculate_adx(data, self.adx_period)
        plus_di = self.indicators.calculate_plus_di(data, self.adx_period)
        minus_di = self.indicators.calculate_minus_di(data, self.adx_period)
        
        # ATR for volatility
        atr = self.indicators.calculate_atr(data, self.atr_period)
        
        # Volume analysis
        volume_sma = data['volume'].rolling(window=self.lookback_volume_periods).mean()
        volume_ratio = data['volume'] / volume_sma
        
        # Price position within channel
        channel_position = (data['close'] - donchian_low) / (donchian_high - donchian_low)
        
        # Volatility expansion
        current_volatility = atr.iloc[-1]
        avg_volatility = atr.rolling(window=20).mean().iloc[-1]
        volatility_expansion = current_volatility / avg_volatility if avg_volatility > 0 else 1
        
        return {
            'donchian_high': donchian_high.iloc[-1],
            'donchian_low': donchian_low.iloc[-1],
            'donchian_mid': donchian_mid.iloc[-1],
            'adx': adx.iloc[-1],
            'plus_di': plus_di.iloc[-1],
            'minus_di': minus_di.iloc[-1],
            'atr': atr.iloc[-1],
            'volume_ratio': volume_ratio.iloc[-1],
            'channel_position': channel_position.iloc[-1],
            'volatility_expansion': volatility_expansion,
            'current_price': data['close'].iloc[-1],
            'prev_high': data['high'].iloc[-2],
            'prev_low': data['low'].iloc[-2]
        }
    
    def _is_valid_setup(self, indicators: Dict) -> bool:
        """Check if market conditions are suitable for breakout trading"""
        # ADX must be above threshold (trending market)
        if indicators['adx'] < self.adx_threshold:
            return False
        
        # Volatility should be expanding
        if indicators['volatility_expansion'] < 0.8:
            return False
        
        # Avoid trading in the middle of the channel
        if 0.3 < indicators['channel_position'] < 0.7:
            return False
        
        return True
    
    def _detect_breakout(self, indicators: Dict, data: pd.DataFrame) -> Optional[Dict]:
        """Detect breakout from Donchian Channel"""
        current_price = indicators['current_price']
        
        # Upper breakout
        if current_price > indicators['donchian_high']:
            breakout_strength = (current_price - indicators['donchian_high']) / indicators['donchian_high']
            if breakout_strength * 100 >= self.min_breakout_percent:
                return {
                    'direction': 'long',
                    'type': 'upper_channel',
                    'strength': breakout_strength,
                    'breakout_level': indicators['donchian_high']
                }
        
        # Lower breakout
        elif current_price < indicators['donchian_low']:
            breakout_strength = (indicators['donchian_low'] - current_price) / indicators['donchian_low']
            if breakout_strength * 100 >= self.min_breakout_percent:
                return {
                    'direction': 'short',
                    'type': 'lower_channel',
                    'strength': breakout_strength,
                    'breakout_level': indicators['donchian_low']
                }
        
        return None
    
    def _validate_volume_profile(self, indicators: Dict, data: pd.DataFrame, 
                                breakout_signal: Dict) -> bool:
        """Validate breakout with volume profile analysis"""
        # Check if volume is above average
        if indicators['volume_ratio'] < self.volume_multiplier:
            self.logger.debug("Breakout rejected: insufficient volume")
            return False
        
        # Calculate volume profile for validation
        self.volume_profile = self._calculate_volume_profile(data)
        
        # Check if breakout is occurring near high volume nodes
        breakout_price = breakout_signal['breakout_level']
        if not self._is_near_volume_node(breakout_price):
            self.logger.debug("Breakout rejected: not near volume node")
            return False
        
        # Check for recent false breakouts
        symbol = data.index[-1] if hasattr(data.index[-1], 'symbol') else 'UNKNOWN'
        if self._has_recent_false_breakout(symbol, breakout_signal['direction']):
            self.logger.debug("Breakout rejected: recent false breakout detected")
            return False
        
        return True
    
    def _calculate_volume_profile(self, data: pd.DataFrame) -> Dict:
        """Calculate volume profile for price levels"""
        # Create price bins
        price_range = data['high'].max() - data['low'].min()
        num_bins = 50
        bin_size = price_range / num_bins
        
        volume_profile = {}
        
        for _, row in data.iterrows():
            # Distribute volume across the candle's range
            candle_low = row['low']
            candle_high = row['high']
            candle_volume = row['volume']
            
            # Find which bins this candle spans
            low_bin = int((candle_low - data['low'].min()) / bin_size)
            high_bin = int((candle_high - data['low'].min()) / bin_size)
            
            # Distribute volume equally across bins
            bins_spanned = max(1, high_bin - low_bin + 1)
            volume_per_bin = candle_volume / bins_spanned
            
            for bin_idx in range(low_bin, high_bin + 1):
                if bin_idx not in volume_profile:
                    volume_profile[bin_idx] = 0
                volume_profile[bin_idx] += volume_per_bin
        
        return volume_profile
    
    def _is_near_volume_node(self, price: float, tolerance: float = 0.02) -> bool:
        """Check if price is near a high volume node"""
        if not self.volume_profile:
            return False
        
        # Find high volume nodes (top 20% by volume)
        sorted_nodes = sorted(self.volume_profile.items(), key=lambda x: x[1], reverse=True)
        high_volume_nodes = sorted_nodes[:len(sorted_nodes) // 5]
        
        # Check if price is near any high volume node
        for node_idx, _ in high_volume_nodes:
            # Convert node index back to price (simplified)
            # In real implementation, store price ranges with volume profile
            if abs(node_idx - price) / price < tolerance:
                return True
        
        return False
    
    def _has_recent_false_breakout(self, symbol: str, direction: str, 
                                   lookback_hours: int = 24) -> bool:
        """Check for recent false breakouts"""
        # Clean old breakouts
        cutoff_time = datetime.now() - timedelta(hours=lookback_hours)
        self.recent_breakouts = [
            b for b in self.recent_breakouts 
            if b['timestamp'] > cutoff_time
        ]
        
        # Check for false breakouts in same direction
        false_breakout_count = sum(
            1 for b in self.recent_breakouts
            if b['symbol'] == symbol and 
               b['direction'] == direction and 
               not b['successful']
        )
        
        return false_breakout_count >= 2
    
    def _calculate_position_parameters(self, indicators: Dict, data: pd.DataFrame,
                                     breakout_signal: Dict) -> Dict:
        """Calculate entry, stop loss, take profit, and position size"""
        atr = indicators['atr']
        current_price = indicators['current_price']
        
        if breakout_signal['direction'] == 'long':
            entry_price = current_price
            stop_loss = breakout_signal['breakout_level'] - (atr * self.stop_loss_atr_mult)
            take_profit = entry_price + (atr * self.take_profit_atr_mult)
        else:  # short
            entry_price = current_price
            stop_loss = breakout_signal['breakout_level'] + (atr * self.stop_loss_atr_mult)
            take_profit = entry_price - (atr * self.take_profit_atr_mult)
        
        # Calculate risk/reward ratio
        risk = abs(entry_price - stop_loss)
        reward = abs(take_profit - entry_price)
        risk_reward = reward / risk if risk > 0 else 0
        
        # Skip if risk/reward is too low
        if risk_reward < self.min_risk_reward:
            stop_loss = stop_loss  # Keep original
            take_profit = entry_price + (risk * self.min_risk_reward * 
                                       (1 if breakout_signal['direction'] == 'long' else -1))
            risk_reward = self.min_risk_reward
        
        # Calculate confidence based on multiple factors
        confidence = self._calculate_confidence(
            indicators, breakout_signal, risk_reward
        )
        
        return {
            'entry_price': Decimal(str(entry_price)),
            'stop_loss': Decimal(str(stop_loss)),
            'take_profit': Decimal(str(take_profit)),
            'confidence': confidence,
            'risk_reward': risk_reward
        }
    
    def _calculate_confidence(self, indicators: Dict, breakout_signal: Dict,
                            risk_reward: float) -> float:
        """Calculate signal confidence based on multiple factors"""
        confidence = 0.5  # Base confidence
        
        # ADX strength bonus (up to 20%)
        if indicators['adx'] > 30:
            confidence += 0.1
        if indicators['adx'] > 40:
            confidence += 0.1
        
        # Volume confirmation bonus (up to 20%)
        if indicators['volume_ratio'] > 2.0:
            confidence += 0.1
        if indicators['volume_ratio'] > 3.0:
            confidence += 0.1
        
        # Breakout strength bonus (up to 10%)
        if breakout_signal['strength'] > 0.01:  # 1% breakout
            confidence += 0.05
        if breakout_signal['strength'] > 0.02:  # 2% breakout
            confidence += 0.05
        
        # Risk/reward bonus (up to 10%)
        if risk_reward > 2.0:
            confidence += 0.05
        if risk_reward > 3.0:
            confidence += 0.05
        
        # Volatility expansion bonus (up to 10%)
        if indicators['volatility_expansion'] > 1.2:
            confidence += 0.1
        
        return min(confidence, 0.95)  # Cap at 95%
    
    async def should_exit(self, position: Position, current_data: pd.DataFrame) -> Tuple[bool, str]:
        """Determine if position should be exited"""
        # Let base class handle standard exits (stop loss, take profit)
        should_exit, reason = await super().should_exit(position, current_data)
        if should_exit:
            return should_exit, reason
        
        # Additional exit conditions for breakout strategy
        current_price = current_data['close'].iloc[-1]
        
        # Check for breakout failure (price returns inside channel)
        if position.direction == 'long':
            if current_price < position.metadata.get('donchian_high', float('inf')):
                return True, "breakout_failure"
        else:  # short
            if current_price > position.metadata.get('donchian_low', 0):
                return True, "breakout_failure"
        
        # Trail stop loss on strong moves
        if self._should_trail_stop(position, current_data):
            new_stop = self._calculate_trailing_stop(position, current_data)
            position.stop_loss = new_stop
            self.logger.info(f"Trailing stop updated to {new_stop}")
        
        return False, ""
    
    def _should_trail_stop(self, position: Position, current_data: pd.DataFrame) -> bool:
        """Determine if stop loss should be trailed"""
        current_price = Decimal(str(current_data['close'].iloc[-1]))
        entry_price = position.entry_price
        
        if position.direction == 'long':
            profit_percent = (current_price - entry_price) / entry_price
            return profit_percent > Decimal('0.02')  # 2% profit
        else:  # short
            profit_percent = (entry_price - current_price) / entry_price
            return profit_percent > Decimal('0.02')  # 2% profit
    
    def _calculate_trailing_stop(self, position: Position, current_data: pd.DataFrame) -> Decimal:
        """Calculate new trailing stop loss"""
        atr = self.indicators.calculate_atr(current_data, self.atr_period).iloc[-1]
        current_price = Decimal(str(current_data['close'].iloc[-1]))
        
        if position.direction == 'long':
            new_stop = current_price - Decimal(str(atr * 1.5))
            return max(new_stop, position.stop_loss)
        else:  # short
            new_stop = current_price + Decimal(str(atr * 1.5))
            return min(new_stop, position.stop_loss)
