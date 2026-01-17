"""
Configuration de gestion des risques
Paramètres pour le risk management, stop-loss, position sizing
"""

from pydantic import BaseModel
from typing import Optional


class EmergencyStopConfig(BaseModel):
    """Configuration d'arrêt d'urgence"""
    total_loss_threshold_percent: float = 0.15  # 15%
    daily_loss_threshold_percent: float = 0.05  # 5%
    max_consecutive_losses: int = 5
    max_drawdown_percent: float = 0.20  # 20%


class RiskConfig(BaseModel):
    """Configuration générale des risques"""
    emergency_stop: EmergencyStopConfig = EmergencyStopConfig()
    max_positions: int = 10
    position_correlation_threshold: float = 0.7
    volatility_lookback_days: int = 30


class StopLossConfig(BaseModel):
    """Configuration des stop-loss"""
    use_atr_based: bool = True
    atr_multiplier: float = 2.0
    max_stop_distance_percent: float = 5.0
    trailing_stop_enabled: bool = True
    trailing_stop_activation_percent: float = 2.0


class PositionSizingConfig(BaseModel):
    """Configuration du dimensionnement des positions"""
    base_position_percent: float = 0.05  # 5%
    min_position_percent: float = 0.01   # 1%
    max_position_percent: float = 0.1    # 10%
    volatility_adjustment: bool = True
    kelly_criterion_enabled: bool = True


class RiskLimitsConfig(BaseModel):
    """Configuration des limites de risque"""
    max_spread_percent: float = 1.0
    min_daily_volume_usdt: float = 100000
    max_drawdown_percent: float = 0.15
    max_daily_loss_percent: float = 0.05
    max_total_exposure_percent: float = 0.25
    max_positions_count: int = 10
    max_sector_exposure_percent: float = 0.15  # 15% par secteur


# Instances globales
RISK_CONFIG = RiskConfig()
STOP_LOSS_CONFIG = StopLossConfig()
POSITION_SIZING_CONFIG = PositionSizingConfig()
RISK_LIMITS_CONFIG = RiskLimitsConfig()
