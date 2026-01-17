"""
Configuration générale du bot de trading
Paramètres globaux, timeframes, exchanges supportés
"""

import os
from decimal import Decimal
from typing import Dict, List, Any
from pydantic import BaseModel, validator


class GeneralConfig(BaseModel):
    """Configuration générale du système"""
    
    # Système
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"
    LOG_ROTATION: str = "1 day"
    LOG_RETENTION: str = "30 days"
    
    # Performance
    MAX_RAM_USAGE_GB: float = 5.0
    MAX_CPU_USAGE_PERCENT: float = 60.0
    MAX_PROCESSING_LATENCY_SECONDS: float = 5.0
    
    # Trading
    DEFAULT_EXCHANGE: str = "binance"
    SUPPORTED_EXCHANGES: List[str] = ["binance", "coinbase", "bitget"]
    
    # Timeframes supportés
    TIMEFRAMES: List[str] = ["1s", "1m", "5m", "15m", "1h", "4h", "1d"]
    DEFAULT_TIMEFRAME: str = "5m"
    
    # Pairs de trading focalisées (shitcoins/memecoins)
    TARGET_PAIRS: List[str] = [
        "SHIB/USDT", "DOGE/USDT", "PEPE/USDT", "FLOKI/USDT", 
        "BONK/USDT", "WIF/USDT", "MEME/USDT", "BABYDOGE/USDT",
        "SATS/USDT", "TURBO/USDT", "HMSTR/USDT"
    ]
    
    # Capital et gestion des risques
    INITIAL_CAPITAL: Decimal = Decimal("1000.0")
    MAX_POSITION_SIZE_PERCENT: float = 0.05  # 5% max par position
    MAX_TOTAL_EXPOSURE_PERCENT: float = 0.25  # 25% total
    
    # Seuils de performance
    TARGET_MONTHLY_ROI: float = 0.05  # 5%
    MAX_DRAWDOWN_PERCENT: float = 0.10  # 10%
    MIN_SHARPE_RATIO: float = 1.5
    MIN_WIN_RATE: float = 0.55  # 55%
    
    # Modes de trading
    PAPER_TRADING: bool = True
    LIVE_TRADING: bool = False
    BACKTESTING: bool = False
    
    # Chemins de données
    DATA_DIR: str = "data"
    LOGS_DIR: str = "logs"
    MODELS_DIR: str = "models"
    BACKTEST_RESULTS_DIR: str = "backtest_results"
    
    @validator('MAX_RAM_USAGE_GB')
    def validate_ram_usage(cls, v):
        if v > 8.0:
            raise ValueError("RAM usage cannot exceed 8GB on this system")
        return v
    
    @validator('MAX_CPU_USAGE_PERCENT')
    def validate_cpu_usage(cls, v):
        if v > 80.0:
            raise ValueError("CPU usage should not exceed 80%")
        return v


class TradingConfig(BaseModel):
    paper_trading: bool = True
    """Configuration spécifique au trading"""
    
    # Ordres
    MIN_ORDER_SIZE_USDT: Decimal = Decimal("10.0")
    MAX_ORDER_SIZE_USDT: Decimal = Decimal("1000.0")
    ORDER_TIMEOUT_SECONDS: int = 30
    
    # Frais (approximatifs)
    TRADING_FEES_PERCENT: float = 0.001  # 0.1%
    SLIPPAGE_PERCENT: float = 0.005  # 0.5%
    
    # Validation des ordres
    VALIDATE_LIQUIDITY: bool = True
    MIN_SPREAD_PERCENT: float = 0.01  # 1%
    MIN_VOLUME_24H_USDT: Decimal = Decimal("100000.0")  # 100k USDT
    
    # Reconnexion et failover
    MAX_RECONNECT_ATTEMPTS: int = 5
    RECONNECT_DELAY_SECONDS: int = 10
    HEALTH_CHECK_INTERVAL_SECONDS: int = 30


class StrategyConfig(BaseModel):
    """Configuration des stratégies"""
    
    # Stratégies actives
    ACTIVE_STRATEGIES: List[str] = [
        "advanced_pump_detection",
        "dynamic_support_resistance", 
        "scalping_adaptive",
        "mean_reversion_dynamic",
        "breakout_volatility"
    ]
    
    # Poids des stratégies pour signal combiné
    STRATEGY_WEIGHTS: Dict[str, float] = {
        "advanced_pump_detection": 0.25,
        "dynamic_support_resistance": 0.20,
        "scalping_adaptive": 0.20,
        "mean_reversion_dynamic": 0.20,
        "breakout_volatility": 0.15
    }
    
    # Indicateurs techniques globaux
    ATR_PERIOD: int = 14
    RSI_PERIOD: int = 14
    EMA_FAST: int = 12
    EMA_SLOW: int = 26
    BOLLINGER_PERIOD: int = 20
    BOLLINGER_STD: float = 2.0
    DONCHIAN_PERIOD: int = 20
    ADX_PERIOD: int = 14
    
    # Seuils de signaux
    RSI_OVERSOLD: float = 30.0
    RSI_OVERBOUGHT: float = 70.0
    ADX_TREND_THRESHOLD: float = 25.0
    VOLUME_SPIKE_MULTIPLIER: float = 2.0


# Configuration globale exportée
GENERAL_CONFIG = GeneralConfig()
TRADING_CONFIG = TradingConfig()
STRATEGY_CONFIG = StrategyConfig()

# Variables d'environnement critiques
API_KEYS_FILE = os.getenv("API_KEYS_FILE", ".env")
LOG_TO_FILE = os.getenv("LOG_TO_FILE", "true").lower() == "true"
EMERGENCY_STOP_ENABLED = os.getenv("EMERGENCY_STOP_ENABLED", "true").lower() == "true"
