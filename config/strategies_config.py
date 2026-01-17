"""
Configuration des stratégies de trading
Paramètres spécifiques pour chaque stratégie
"""

from pydantic import BaseModel
from typing import List, Dict, Optional


class AdvancedPumpDetectionConfig(BaseModel):
    """Configuration pour la stratégie de détection de pumps"""
    volume_spike_threshold: float = 3.0
    price_spike_threshold: float = 5.0
    time_window_minutes: int = 5
    rsi_max_threshold: float = 85.0
    cooldown_minutes: int = 30
    atr_multiplier: float = 2.0
    stop_loss_percent: float = 3.0
    take_profit_percent: float = 8.0


class DynamicSupportResistanceConfig(BaseModel):
    """Configuration pour support/résistance dynamique"""
    lookback_periods: int = 50
    touch_tolerance_percent: float = 0.5
    min_touches: int = 2
    bollinger_period: int = 20
    bollinger_std: float = 2.0


class ScalpingAdaptiveConfig(BaseModel):
    """Configuration pour scalping adaptatif"""
    atr_period: int = 14
    atr_multiplier: float = 1.5
    min_spread_percent: float = 0.05
    max_position_duration_minutes: int = 30


class MeanReversionDynamicConfig(BaseModel):
    """Configuration pour mean reversion dynamique"""
    ema_period: int = 20
    rsi_period: int = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    bollinger_period: int = 20
    bollinger_std: float = 2.0


class BreakoutVolatilityConfig(BaseModel):
    """Configuration pour breakout volatilité"""
    donchian_period: int = 20
    adx_period: int = 14
    adx_threshold: float = 25.0
    volume_multiplier: float = 2.0
    min_breakout_percent: float = 2.0


# Instances globales
PUMP_DETECTION_CONFIG = AdvancedPumpDetectionConfig()
SUPPORT_RESISTANCE_CONFIG = DynamicSupportResistanceConfig()
SCALPING_ADAPTIVE_CONFIG = ScalpingAdaptiveConfig()
MEAN_REVERSION_CONFIG = MeanReversionDynamicConfig()

BREAKOUT_VOLATILITY_CONFIG = BreakoutVolatilityConfig()

# Liste des stratégies actives par défaut
active_strategies = [
    "advanced_pump_detection",
    "dynamic_support_resistance"
]
