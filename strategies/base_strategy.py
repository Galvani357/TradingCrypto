"""
Classe de base abstraite pour toutes les stratégies de trading
Définit l'interface commune et les fonctionnalités partagées
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from decimal import Decimal
import pandas as pd
import numpy as np
from dataclasses import dataclass

from data_collection.data_structures import Candle, Tick, market_data_cache
from utils.logger import get_logger


@dataclass
class Signal:
    """Signal de trading généré par une stratégie"""
    action: str  # "BUY", "SELL", "HOLD"
    symbol: str
    confidence: float  # 0.0 à 1.0
    reason: str
    timestamp: datetime
    
    # Prix et quantités suggérés
    suggested_price: Optional[Decimal] = None
    suggested_quantity: Optional[Decimal] = None
    stop_loss: Optional[Decimal] = None
    take_profit: Optional[Decimal] = None
    
    # Données techniques
    indicators: Dict[str, Any] = None
    entry_conditions: List[str] = None
    risk_score: float = 0.0  # 0.0 = faible risque, 1.0 = risque élevé
    
    def __post_init__(self):
        if self.indicators is None:
            self.indicators = {}
        if self.entry_conditions is None:
            self.entry_conditions = []


class BaseStrategy(ABC):
    """
    Classe de base abstraite pour toutes les stratégies de trading
    Fournit l'interface commune et les utilitaires partagés
    """
    
    def __init__(self, name: str, config: Any):
        self.name = name
        self.config = config
        self.logger = get_logger(f"strategy.{name}")
        
        # État de la stratégie
        self.active = False
        self.initialized = False
        
        # Cache des données
        self._data_cache: Dict[str, List[Candle]] = {}
        self._indicators_cache: Dict[str, Dict[str, Any]] = {}
        
        # Historique des signaux
        self._signal_history: List[Signal] = []
        self._max_history_size = 1000
        
        # Métriques de performance
        self._performance_metrics = {
            "total_signals": 0,
            "buy_signals": 0,
            "sell_signals": 0,
            "hold_signals": 0,
            "avg_confidence": 0.0,
            "last_signal_time": None
        }
        
        # Timeframes requis par la stratégie
        self._required_timeframes = ["5m"]
        
        # Indicateurs requis
        self._required_indicators = []
        
    @abstractmethod
    async def initialize(self):
        """
        Initialise la stratégie
        À implémenter dans chaque stratégie spécifique
        """
        pass
        
    @abstractmethod
    async def analyze(self, market_data: Union[Candle, Tick, Dict[str, Any]]) -> Optional[Signal]:
        """
        Analyse les données de marché et génère un signal
        
        Args:
            market_data: Données de marché (bougie, tick, etc.)
            
        Returns:
            Signal ou None si pas de signal
        """
        pass
        
    async def cleanup(self):
        """Nettoie les ressources de la stratégie"""
        self._data_cache.clear()
        self._indicators_cache.clear()
        self.logger.info(f"Strategy {self.name} cleaned up")
        
    def update_config(self, new_config: Any):
        """Met à jour la configuration de la stratégie"""
        old_config = self.config
        self.config = new_config
        
        self.logger.info(f"Strategy {self.name} configuration updated")
        
        # Hook pour réagir aux changements de config
        self.on_config_updated(old_config, new_config)
        
    def on_config_updated(self, old_config: Any, new_config: Any):
        """Hook appelé lors de la mise à jour de configuration"""
        pass
        
    def get_required_timeframes(self) -> List[str]:
        """Retourne les timeframes requis par cette stratégie"""
        return self._required_timeframes.copy()
        
    def get_required_indicators(self) -> List[str]:
        """Retourne les indicateurs requis par cette stratégie"""
        return self._required_indicators.copy()
        
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Retourne les métriques de performance"""
        return self._performance_metrics.copy()
        
    def get_signal_history(self, count: int = 100) -> List[Signal]:
        """Retourne l'historique des signaux"""
        return self._signal_history[-count:]
        
    def _record_signal(self, signal: Signal):
        """Enregistre un signal dans l'historique"""
        self._signal_history.append(signal)
        
        # Limite la taille de l'historique
        if len(self._signal_history) > self._max_history_size:
            self._signal_history = self._signal_history[-self._max_history_size:]
            
        # Met à jour les métriques
        self._performance_metrics["total_signals"] += 1
        self._performance_metrics["last_signal_time"] = signal.timestamp
        
        if signal.action == "BUY":
            self._performance_metrics["buy_signals"] += 1
        elif signal.action == "SELL":
            self._performance_metrics["sell_signals"] += 1
        else:
            self._performance_metrics["hold_signals"] += 1
            
        # Moyenne mobile de la confiance
        total = self._performance_metrics["total_signals"]
        current_avg = self._performance_metrics["avg_confidence"]
        self._performance_metrics["avg_confidence"] = (
            (current_avg * (total - 1) + signal.confidence) / total
        )
        
    # === UTILITAIRES POUR DONNÉES DE MARCHÉ ===
    
    def _get_candles(self, symbol: str, timeframe: str, count: int = 100) -> List[Candle]:
        """
        Récupère les bougies depuis le cache
        
        Args:
            symbol: Symbole à récupérer
            timeframe: Timeframe des bougies
            count: Nombre de bougies à récupérer
            
        Returns:
            Liste des bougies triées par timestamp croissant
        """
        cache_key = f"{symbol}_{timeframe}"
        
        # Utilise le cache local si disponible
        if cache_key in self._data_cache:
            cached_candles = self._data_cache[cache_key]
            if len(cached_candles) >= count:
                return cached_candles[-count:]
                
        # Récupère depuis le cache global
        candles = market_data_cache.get_candles(symbol, timeframe, count)
        
        # Met à jour le cache local
        self._data_cache[cache_key] = candles
        
        return candles
        
    def _get_latest_candle(self, symbol: str, timeframe: str) -> Optional[Candle]:
        """Récupère la dernière bougie"""
        candles = self._get_candles(symbol, timeframe, 1)
        return candles[0] if candles else None
        
    def _candles_to_dataframe(self, candles: List[Candle]) -> pd.DataFrame:
        """Convertit une liste de bougies en DataFrame pandas"""
        if not candles:
            return pd.DataFrame()
            
        data = []
        for candle in candles:
            data.append({
                'timestamp': candle.open_time,
                'open': float(candle.open_price),
                'high': float(candle.high_price),
                'low': float(candle.low_price),
                'close': float(candle.close_price),
                'volume': float(candle.volume)
            })
            
        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)
        df.sort_index(inplace=True)
        
        return df
        
    # === INDICATEURS TECHNIQUES DE BASE ===
    
    def _calculate_sma(self, values: Union[List[float], pd.Series], period: int) -> Optional[float]:
        """Calcule la moyenne mobile simple"""
        if len(values) < period:
            return None
            
        if isinstance(values, list):
            return sum(values[-period:]) / period
        else:
            return values.rolling(window=period).mean().iloc[-1]
            
    def _calculate_ema(self, values: Union[List[float], pd.Series], period: int) -> Optional[float]:
        """Calcule la moyenne mobile exponentielle"""
        if len(values) < period:
            return None
            
        if isinstance(values, list):
            # Calcul EMA manuel
            multiplier = 2 / (period + 1)
            ema = values[0]  # Commence avec la première valeur
            
            for value in values[1:]:
                ema = (value * multiplier) + (ema * (1 - multiplier))
                
            return ema
        else:
            return values.ewm(span=period).mean().iloc[-1]
            
    def _calculate_rsi(self, prices: Union[List[float], pd.Series], period: int = 14) -> Optional[float]:
        """Calcule l'indice de force relative (RSI)"""
        if len(prices) < period + 1:
            return None
            
        if isinstance(prices, list):
            prices = pd.Series(prices)
            
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi.iloc[-1] if not pd.isna(rsi.iloc[-1]) else None
        
    def _calculate_bollinger_bands(
        self, 
        prices: Union[List[float], pd.Series], 
        period: int = 20, 
        std_dev: float = 2
    ) -> Optional[Dict[str, float]]:
        """Calcule les bandes de Bollinger"""
        if len(prices) < period:
            return None
            
        if isinstance(prices, list):
            prices = pd.Series(prices)
            
        sma = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        
        if pd.isna(sma.iloc[-1]) or pd.isna(std.iloc[-1]):
            return None
            
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        
        return {
            "middle": sma.iloc[-1],
            "upper": upper_band.iloc[-1],
            "lower": lower_band.iloc[-1],
            "bandwidth": (upper_band.iloc[-1] - lower_band.iloc[-1]) / sma.iloc[-1] * 100
        }
        
    def _calculate_atr(self, candles: List[Candle], period: int = 14) -> Optional[float]:
        """Calcule l'Average True Range"""
        if len(candles) < period + 1:
            return None
            
        true_ranges = []
        
        for i in range(1, len(candles)):
            high = float(candles[i].high_price)
            low = float(candles[i].low_price)
            prev_close = float(candles[i-1].close_price)
            
            tr = max(
                high - low,
                abs(high - prev_close),
                abs(low - prev_close)
            )
            
            true_ranges.append(tr)
            
        if len(true_ranges) < period:
            return None
            
        # ATR est la moyenne mobile des True Ranges
        return sum(true_ranges[-period:]) / period
        
    def _calculate_macd(
        self, 
        prices: Union[List[float], pd.Series], 
        fast: int = 12, 
        slow: int = 26, 
        signal: int = 9
    ) -> Optional[Dict[str, float]]:
        """Calcule le MACD"""
        if len(prices) < slow + signal:
            return None
            
        if isinstance(prices, list):
            prices = pd.Series(prices)
            
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        histogram = macd_line - signal_line
        
        if pd.isna(macd_line.iloc[-1]) or pd.isna(signal_line.iloc[-1]):
            return None
            
        return {
            "macd": macd_line.iloc[-1],
            "signal": signal_line.iloc[-1],
            "histogram": histogram.iloc[-1]
        }
        
    def _calculate_stochastic(
        self, 
        candles: List[Candle], 
        k_period: int = 14, 
        d_period: int = 3
    ) -> Optional[Dict[str, float]]:
        """Calcule l'oscillateur stochastique"""
        if len(candles) < k_period:
            return None
            
        # %K calculation
        current_close = float(candles[-1].close_price)
        
        # Trouve le plus haut et plus bas sur la période
        highs = [float(c.high_price) for c in candles[-k_period:]]
        lows = [float(c.low_price) for c in candles[-k_period:]]
        
        highest_high = max(highs)
        lowest_low = min(lows)
        
        if highest_high == lowest_low:
            return None
            
        k_percent = ((current_close - lowest_low) / (highest_high - lowest_low)) * 100
        
        # %D calculation (simple moving average of %K)
        if len(candles) >= k_period + d_period - 1:
            k_values = []
            for i in range(d_period):
                idx = -(i + 1)
                if abs(idx) <= len(candles):
                    close = float(candles[idx].close_price)
                    period_highs = [float(c.high_price) for c in candles[idx-k_period+1:idx+1]]
                    period_lows = [float(c.low_price) for c in candles[idx-k_period+1:idx+1]]
                    
                    if period_highs and period_lows:
                        ph = max(period_highs)
                        pl = min(period_lows)
                        if ph != pl:
                            k_val = ((close - pl) / (ph - pl)) * 100
                            k_values.append(k_val)
                            
            d_percent = sum(k_values) / len(k_values) if k_values else k_percent
        else:
            d_percent = k_percent
            
        return {
            "k": k_percent,
            "d": d_percent
        }
        
    # === UTILITAIRES D'ANALYSE ===
    
    def _is_bullish_candle(self, candle: Candle) -> bool:
        """Vérifie si une bougie est haussière"""
        return candle.close_price > candle.open_price
        
    def _is_bearish_candle(self, candle: Candle) -> bool:
        """Vérifie si une bougie est baissière"""
        return candle.close_price < candle.open_price
        
    def _is_doji(self, candle: Candle, threshold: float = 0.1) -> bool:
        """Vérifie si une bougie est un doji"""
        body_size = abs(float(candle.close_price - candle.open_price))
        range_size = float(candle.high_price - candle.low_price)
        
        if range_size == 0:
            return True
            
        body_ratio = (body_size / range_size) * 100
        return body_ratio <= threshold
        
    def _calculate_price_change_percent(self, old_price: Decimal, new_price: Decimal) -> float:
        """Calcule le changement de prix en pourcentage"""
        if old_price == 0:
            return 0.0
            
        return float(((new_price - old_price) / old_price) * 100)
        
    def _is_support_level(self, price: Decimal, candles: List[Candle], tolerance: float = 0.5) -> bool:
        """Vérifie si un prix correspond à un niveau de support"""
        price_float = float(price)
        
        touches = 0
        for candle in candles:
            low = float(candle.low_price)
            if abs((low - price_float) / price_float * 100) <= tolerance:
                touches += 1
                
        return touches >= 2
        
    def _is_resistance_level(self, price: Decimal, candles: List[Candle], tolerance: float = 0.5) -> bool:
        """Vérifie si un prix correspond à un niveau de résistance"""
        price_float = float(price)
        
        touches = 0
        for candle in candles:
            high = float(candle.high_price)
            if abs((high - price_float) / price_float * 100) <= tolerance:
                touches += 1
                
        return touches >= 2
        
    def _detect_pattern(self, candles: List[Candle], pattern_name: str) -> bool:
        """Détecte des patterns de chandeliers japonais basiques"""
        if len(candles) < 3:
            return False
            
        last_3 = candles[-3:]
        
        if pattern_name == "hammer":
            return self._is_hammer(last_3[-1])
        elif pattern_name == "shooting_star":
            return self._is_shooting_star(last_3[-1])
        elif pattern_name == "bullish_engulfing":
            return (self._is_bearish_candle(last_3[-2]) and 
                   self._is_bullish_candle(last_3[-1]) and
                   last_3[-1].open_price < last_3[-2].close_price and
                   last_3[-1].close_price > last_3[-2].open_price)
        elif pattern_name == "bearish_engulfing":
            return (self._is_bullish_candle(last_3[-2]) and 
                   self._is_bearish_candle(last_3[-1]) and
                   last_3[-1].open_price > last_3[-2].close_price and
                   last_3[-1].close_price < last_3[-2].open_price)
        else:
            return False
            
    def _is_hammer(self, candle: Candle) -> bool:
        """Détecte un pattern marteau"""
        body_size = float(abs(candle.close_price - candle.open_price))
        lower_shadow = float(min(candle.open_price, candle.close_price) - candle.low_price)
        upper_shadow = float(candle.high_price - max(candle.open_price, candle.close_price))
        
        return (lower_shadow >= 2 * body_size and 
               upper_shadow <= body_size * 0.1 and
               body_size > 0)
               
    def _is_shooting_star(self, candle: Candle) -> bool:
        """Détecte un pattern étoile filante"""
        body_size = float(abs(candle.close_price - candle.open_price))
        lower_shadow = float(min(candle.open_price, candle.close_price) - candle.low_price)
        upper_shadow = float(candle.high_price - max(candle.open_price, candle.close_price))
        
        return (upper_shadow >= 2 * body_size and 
               lower_shadow <= body_size * 0.1 and
               body_size > 0)
               
    # === CACHE DES INDICATEURS ===
    
    def _get_cached_indicator(self, symbol: str, indicator_name: str, params: str = "") -> Optional[Any]:
        """Récupère un indicateur depuis le cache"""
        cache_key = f"{symbol}_{indicator_name}_{params}"
        return self._indicators_cache.get(cache_key)
        
    def _cache_indicator(self, symbol: str, indicator_name: str, value: Any, params: str = ""):
        """Met en cache un indicateur"""
        cache_key = f"{symbol}_{indicator_name}_{params}"
        self._indicators_cache[cache_key] = {
            "value": value,
            "timestamp": datetime.utcnow(),
            "params": params
        }
        
        # Nettoie le cache si trop volumineux
        if len(self._indicators_cache) > 10000:
            # Garde seulement les 5000 plus récents
            sorted_items = sorted(
                self._indicators_cache.items(),
                key=lambda x: x[1]["timestamp"],
                reverse=True
            )
            self._indicators_cache = dict(sorted_items[:5000])
            
    # === VALIDATION DES SIGNAUX ===
    
    def _validate_signal(self, signal: Signal) -> bool:
        """Valide un signal avant de l'envoyer"""
        # Vérifications de base
        if signal.action not in ["BUY", "SELL", "HOLD"]:
            return False
            
        if not (0.0 <= signal.confidence <= 1.0):
            return False
            
        if signal.symbol not in self._get_candles(signal.symbol, "5m", 1):
            # Vérifie qu'on a des données pour ce symbole
            candles = self._get_candles(signal.symbol, "5m", 1)
            if not candles:
                return False
                
        return True
        
    # === UTILITAIRES DE LOGGING ===
    
    def _log_signal(self, signal: Signal):
        """Log un signal généré"""
        self.logger.info(
            f"Signal generated: {signal.action} {signal.symbol} "
            f"(confidence: {signal.confidence:.2f}, reason: {signal.reason})"
        )
        
    def _log_analysis(self, symbol: str, analysis_data: Dict[str, Any]):
        """Log les données d'analyse pour debug"""
        self.logger.debug(f"Analysis for {symbol}: {analysis_data}")
        
    # === MÉTHODES UTILITAIRES FINALES ===
    
    def is_active(self) -> bool:
        """Vérifie si la stratégie est active"""
        return self.active and self.initialized
        
    def get_status(self) -> Dict[str, Any]:
        """Retourne le statut complet de la stratégie"""
        return {
            "name": self.name,
            "active": self.active,
            "initialized": self.initialized,
            "required_timeframes": self._required_timeframes,
            "required_indicators": self._required_indicators,
            "performance_metrics": self._performance_metrics,
            "cache_size": len(self._data_cache),
            "indicators_cache_size": len(self._indicators_cache),
            "signal_history_size": len(self._signal_history)
        }


# Décorateur pour les stratégies
def strategy_method(func):
    """Décorateur pour marquer les méthodes de stratégie"""
    func._is_strategy_method = True
    return func


# Exceptions spécifiques aux stratégies
class StrategyError(Exception):
    """Exception de base pour les erreurs de stratégie"""
    pass


class InsufficientDataError(StrategyError):
    """Erreur quand il n'y a pas assez de données"""
    pass


class InvalidSignalError(StrategyError):
    """Erreur quand un signal est invalide"""
    pass


class ConfigurationError(StrategyError):
    """Erreur de configuration de stratégie"""
    pass
