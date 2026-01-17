"""
Indicateurs techniques optimisés pour le trading haute fréquence
Calculs vectorisés et cache pour performance maximale
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Union, Tuple
from decimal import Decimal
from functools import lru_cache
import numba as nb
from collections import deque

from data_collection.data_structures import Candle


class TechnicalIndicators:
    """
    Classe d'indicateurs techniques optimisés
    Utilise la vectorisation et le cache pour performance maximale
    """
    
    def __init__(self, cache_size: int = 1000):
        self.cache_size = cache_size
        self._cache = {}
        
    # === MOYENNES MOBILES ===
    
    @staticmethod
    @nb.jit(nopython=True)
    def _sma_numba(values: np.ndarray, period: int) -> np.ndarray:
        """SMA optimisé avec Numba"""
        n = len(values)
        result = np.empty(n)
        result[:period-1] = np.nan
        
        for i in range(period-1, n):
            result[i] = np.mean(values[i-period+1:i+1])
            
        return result
        
    def sma(self, values: Union[List[float], np.ndarray, pd.Series], period: int) -> np.ndarray:
        """Simple Moving Average"""
        if isinstance(values, (list, pd.Series)):
            values = np.array(values, dtype=np.float64)
            
        return self._sma_numba(values, period)
        
    @staticmethod
    @nb.jit(nopython=True)
    def _ema_numba(values: np.ndarray, period: int) -> np.ndarray:
        """EMA optimisé avec Numba"""
        n = len(values)
        result = np.empty(n)
        alpha = 2.0 / (period + 1)
        
        result[0] = values[0]
        for i in range(1, n):
            result[i] = alpha * values[i] + (1 - alpha) * result[i-1]
            
        return result
        
    def ema(self, values: Union[List[float], np.ndarray, pd.Series], period: int) -> np.ndarray:
        """Exponential Moving Average"""
        if isinstance(values, (list, pd.Series)):
            values = np.array(values, dtype=np.float64)
            
        return self._ema_numba(values, period)
        
    def wma(self, values: Union[List[float], np.ndarray], period: int) -> np.ndarray:
        """Weighted Moving Average"""
        values = np.array(values, dtype=np.float64)
        weights = np.arange(1, period + 1)
        
        def weighted_mean(x):
            return np.average(x, weights=weights)
            
        return pd.Series(values).rolling(window=period).apply(weighted_mean, raw=True).values
        
    # === OSCILLATEURS ===
    
    @staticmethod
    @nb.jit(nopython=True)
    def _rsi_numba(prices: np.ndarray, period: int) -> np.ndarray:
        """RSI optimisé avec Numba"""
        n = len(prices)
        deltas = np.diff(prices)
        
        gains = np.where(deltas > 0, deltas, 0.0)
        losses = np.where(deltas < 0, -deltas, 0.0)
        
        avg_gains = np.empty(n-1)
        avg_losses = np.empty(n-1)
        
        # Premier calcul
        avg_gains[period-1] = np.mean(gains[:period])
        avg_losses[period-1] = np.mean(losses[:period])
        
        # Calcul lissé
        for i in range(period, n-1):
            avg_gains[i] = (avg_gains[i-1] * (period-1) + gains[i]) / period
            avg_losses[i] = (avg_losses[i-1] * (period-1) + losses[i]) / period
            
        # RSI
        rsi = np.empty(n)
        rsi[:period] = np.nan
        
        for i in range(period, n):
            if avg_losses[i-1] == 0:
                rsi[i] = 100.0
            else:
                rs = avg_gains[i-1] / avg_losses[i-1]
                rsi[i] = 100.0 - (100.0 / (1.0 + rs))
                
        return rsi
        
    def rsi(self, prices: Union[List[float], np.ndarray], period: int = 14) -> np.ndarray:
        """Relative Strength Index"""
        if isinstance(prices, list):
            prices = np.array(prices, dtype=np.float64)
            
        return self._rsi_numba(prices, period)
        
    def stochastic(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, 
                  k_period: int = 14, d_period: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """Stochastic Oscillator"""
        highs = np.array(highs, dtype=np.float64)
        lows = np.array(lows, dtype=np.float64)
        closes = np.array(closes, dtype=np.float64)
        
        n = len(closes)
        k_percent = np.empty(n)
        k_percent[:k_period-1] = np.nan
        
        for i in range(k_period-1, n):
            highest_high = np.max(highs[i-k_period+1:i+1])
            lowest_low = np.min(lows[i-k_period+1:i+1])
            
            if highest_high == lowest_low:
                k_percent[i] = 50.0
            else:
                k_percent[i] = ((closes[i] - lowest_low) / (highest_high - lowest_low)) * 100
                
        # %D (SMA of %K)
        d_percent = self.sma(k_percent, d_period)
        
        return k_percent, d_percent
        
    def williams_r(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, 
                   period: int = 14) -> np.ndarray:
        """Williams %R"""
        highs = np.array(highs, dtype=np.float64)
        lows = np.array(lows, dtype=np.float64)
        closes = np.array(closes, dtype=np.float64)
        
        n = len(closes)
        wr = np.empty(n)
        wr[:period-1] = np.nan
        
        for i in range(period-1, n):
            highest_high = np.max(highs[i-period+1:i+1])
            lowest_low = np.min(lows[i-period+1:i+1])
            
            if highest_high == lowest_low:
                wr[i] = -50.0
            else:
                wr[i] = ((highest_high - closes[i]) / (highest_high - lowest_low)) * -100
                
        return wr
        
    # === VOLATILITÉ ===
    
    def atr(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, 
            period: int = 14) -> np.ndarray:
        """Average True Range"""
        highs = np.array(highs, dtype=np.float64)
        lows = np.array(lows, dtype=np.float64)
        closes = np.array(closes, dtype=np.float64)
        
        # True Range
        h_l = highs - lows
        h_c = np.abs(highs - np.roll(closes, 1))
        l_c = np.abs(lows - np.roll(closes, 1))
        
        tr = np.maximum(h_l, np.maximum(h_c, l_c))
        tr[0] = h_l[0]  # Premier élément
        
        # ATR (EMA du True Range)
        return self.ema(tr, period)
        
    def bollinger_bands(self, prices: np.ndarray, period: int = 20, 
                       std_dev: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Bollinger Bands"""
        prices = np.array(prices, dtype=np.float64)
        
        # Moyenne mobile
        middle = self.sma(prices, period)
        
        # Écart-type mobile
        std = pd.Series(prices).rolling(window=period).std().values
        
        # Bandes
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        return upper, middle, lower
        
    def keltner_channels(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray,
                        period: int = 20, multiplier: float = 2.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Keltner Channels"""
        # Ligne centrale (EMA)
        middle = self.ema(closes, period)
        
        # ATR
        atr_values = self.atr(highs, lows, closes, period)
        
        # Canaux
        upper = middle + (atr_values * multiplier)
        lower = middle - (atr_values * multiplier)
        
        return upper, middle, lower
        
    # === TENDANCE ===
    
    def macd(self, prices: np.ndarray, fast: int = 12, slow: int = 26, 
             signal: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """MACD (Moving Average Convergence Divergence)"""
        prices = np.array(prices, dtype=np.float64)
        
        ema_fast = self.ema(prices, fast)
        ema_slow = self.ema(prices, slow)
        
        macd_line = ema_fast - ema_slow
        signal_line = self.ema(macd_line, signal)
        histogram = macd_line - signal_line
        
        return macd_line, signal_line, histogram
        
    def adx(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, 
            period: int = 14) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Average Directional Index"""
        highs = np.array(highs, dtype=np.float64)
        lows = np.array(lows, dtype=np.float64)
        closes = np.array(closes, dtype=np.float64)
        
        # True Range
        tr = self.atr(highs, lows, closes, 1)
        
        # Directional Movement
        dm_plus = np.where((highs - np.roll(highs, 1)) > (np.roll(lows, 1) - lows), 
                          np.maximum(highs - np.roll(highs, 1), 0), 0)
        dm_minus = np.where((np.roll(lows, 1) - lows) > (highs - np.roll(highs, 1)), 
                           np.maximum(np.roll(lows, 1) - lows, 0), 0)
        
        dm_plus[0] = 0
        dm_minus[0] = 0
        
        # Smoothed values
        tr_smooth = self.ema(tr, period)
        dm_plus_smooth = self.ema(dm_plus, period)
        dm_minus_smooth = self.ema(dm_minus, period)
        
        # Directional Indicators
        di_plus = 100 * (dm_plus_smooth / tr_smooth)
        di_minus = 100 * (dm_minus_smooth / tr_smooth)
        
        # ADX
        dx = 100 * np.abs(di_plus - di_minus) / (di_plus + di_minus)
        dx = np.where(np.isnan(dx), 0, dx)
        
        adx_values = self.ema(dx, period)
        
        return adx_values, di_plus, di_minus
        
    def aroon(self, highs: np.ndarray, lows: np.ndarray, period: int = 14) -> Tuple[np.ndarray, np.ndarray]:
        """Aroon Indicator"""
        highs = np.array(highs, dtype=np.float64)
        lows = np.array(lows, dtype=np.float64)
        
        n = len(highs)
        aroon_up = np.empty(n)
        aroon_down = np.empty(n)
        
        aroon_up[:period] = np.nan
        aroon_down[:period] = np.nan
        
        for i in range(period, n):
            # Trouve les indices des plus hauts et plus bas récents
            high_idx = np.argmax(highs[i-period:i+1])
            low_idx = np.argmin(lows[i-period:i+1])
            
            aroon_up[i] = ((period - high_idx) / period) * 100
            aroon_down[i] = ((period - low_idx) / period) * 100
            
        return aroon_up, aroon_down
        
    # === VOLUME ===
    
    def obv(self, closes: np.ndarray, volumes: np.ndarray) -> np.ndarray:
        """On Balance Volume"""
        closes = np.array(closes, dtype=np.float64)
        volumes = np.array(volumes, dtype=np.float64)
        
        price_changes = np.diff(closes)
        obv_values = np.empty(len(closes))
        obv_values[0] = volumes[0]
        
        for i in range(1, len(closes)):
            if price_changes[i-1] > 0:
                obv_values[i] = obv_values[i-1] + volumes[i]
            elif price_changes[i-1] < 0:
                obv_values[i] = obv_values[i-1] - volumes[i]
            else:
                obv_values[i] = obv_values[i-1]
                
        return obv_values
        
    def vwap(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, 
             volumes: np.ndarray) -> np.ndarray:
        """Volume Weighted Average Price"""
        typical_prices = (highs + lows + closes) / 3
        vwap_values = np.cumsum(typical_prices * volumes) / np.cumsum(volumes)
        
        return vwap_values
        
    def mfi(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, 
            volumes: np.ndarray, period: int = 14) -> np.ndarray:
        """Money Flow Index"""
        typical_prices = (highs + lows + closes) / 3
        money_flow = typical_prices * volumes
        
        n = len(typical_prices)
        mfi_values = np.empty(n)
        mfi_values[:period] = np.nan
        
        for i in range(period, n):
            price_changes = np.diff(typical_prices[i-period:i+1])
            mf_period = money_flow[i-period+1:i+1]
            
            positive_mf = np.sum(mf_period[1:][price_changes > 0])
            negative_mf = np.sum(mf_period[1:][price_changes < 0])
            
            if negative_mf == 0:
                mfi_values[i] = 100
            else:
                money_ratio = positive_mf / negative_mf
                mfi_values[i] = 100 - (100 / (1 + money_ratio))
                
        return mfi_values
        
    # === PATTERNS ET SIGNAUX ===
    
    def donchian_channels(self, highs: np.ndarray, lows: np.ndarray, 
                         period: int = 20) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Donchian Channels"""
        highs = np.array(highs, dtype=np.float64)
        lows = np.array(lows, dtype=np.float64)
        
        upper = pd.Series(highs).rolling(window=period).max().values
        lower = pd.Series(lows).rolling(window=period).min().values
        middle = (upper + lower) / 2
        
        return upper, middle, lower
        
    def pivot_points(self, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> Dict[str, float]:
        """Pivot Points (pour la session précédente)"""
        if len(highs) == 0:
            return {}
            
        h = highs[-1]
        l = lows[-1]
        c = closes[-1]
        
        pivot = (h + l + c) / 3
        
        return {
            'pivot': pivot,
            'r1': 2 * pivot - l,
            'r2': pivot + (h - l),
            'r3': h + 2 * (pivot - l),
            's1': 2 * pivot - h,
            's2': pivot - (h - l),
            's3': l - 2 * (h - pivot)
        }
        
    def support_resistance_levels(self, highs: np.ndarray, lows: np.ndarray, 
                                 window: int = 10, min_touches: int = 2) -> List[float]:
        """Détecte les niveaux de support et résistance"""
        levels = []
        
        # Trouve les pics et creux locaux
        for i in range(window, len(highs) - window):
            # Pic local (résistance potentielle)
            if highs[i] == np.max(highs[i-window:i+window+1]):
                level = highs[i]
                touches = self._count_touches(highs, level, 0.01)  # 1% tolerance
                if touches >= min_touches:
                    levels.append(level)
                    
            # Creux local (support potentiel)
            if lows[i] == np.min(lows[i-window:i+window+1]):
                level = lows[i]
                touches = self._count_touches(lows, level, 0.01)
                if touches >= min_touches:
                    levels.append(level)
                    
        return sorted(set(levels))
        
    def _count_touches(self, prices: np.ndarray, level: float, tolerance: float) -> int:
        """Compte les touches d'un niveau de prix"""
        touches = 0
        for price in prices:
            if abs(price - level) / level <= tolerance:
                touches += 1
        return touches
        
    # === UTILITAIRES ===
    
    def crossover(self, series1: np.ndarray, series2: np.ndarray) -> np.ndarray:
        """Détecte les croisements (series1 croise au-dessus de series2)"""
        return (series1 > series2) & (np.roll(series1, 1) <= np.roll(series2, 1))
        
    def crossunder(self, series1: np.ndarray, series2: np.ndarray) -> np.ndarray:
        """Détecte les croisements (series1 croise en-dessous de series2)"""
        return (series1 < series2) & (np.roll(series1, 1) >= np.roll(series2, 1))
        
    def highest(self, values: np.ndarray, period: int) -> np.ndarray:
        """Plus haute valeur sur une période"""
        return pd.Series(values).rolling(window=period).max().values
        
    def lowest(self, values: np.ndarray, period: int) -> np.ndarray:
        """Plus basse valeur sur une période"""
        return pd.Series(values).rolling(window=period).min().values
        
    def change(self, values: np.ndarray, period: int = 1) -> np.ndarray:
        """Changement par rapport à N périodes précédentes"""
        return values - np.roll(values, period)
        
    def percent_change(self, values: np.ndarray, period: int = 1) -> np.ndarray:
        """Changement en pourcentage"""
        old_values = np.roll(values, period)
        return np.where(old_values != 0, (values - old_values) / old_values * 100, 0)
        
    # === MÉTHODES POUR CANDLESTICKS ===
    
    def candles_to_arrays(self, candles: List[Candle]) -> Dict[str, np.ndarray]:
        """Convertit une liste de bougies en arrays numpy"""
        if not candles:
            return {}
            
        return {
            'open': np.array([float(c.open_price) for c in candles]),
            'high': np.array([float(c.high_price) for c in candles]),
            'low': np.array([float(c.low_price) for c in candles]),
            'close': np.array([float(c.close_price) for c in candles]),
            'volume': np.array([float(c.volume) for c in candles]),
            'timestamp': np.array([c.open_time for c in candles])
        }
        
    def all_indicators(self, candles: List[Candle], 
                      periods: Dict[str, int] = None) -> Dict[str, np.ndarray]:
        """Calcule tous les indicateurs principaux pour des bougies"""
        if not candles:
            return {}
            
        if periods is None:
            periods = {
                'sma_short': 10,
                'sma_long': 20,
                'ema_short': 12,
                'ema_long': 26,
                'rsi': 14,
                'atr': 14,
                'bb': 20,
                'macd_fast': 12,
                'macd_slow': 26,
                'macd_signal': 9
            }
            
        arrays = self.candles_to_arrays(candles)
        
        indicators = {}
        
        # Moyennes mobiles
        indicators['sma_short'] = self.sma(arrays['close'], periods['sma_short'])
        indicators['sma_long'] = self.sma(arrays['close'], periods['sma_long'])
        indicators['ema_short'] = self.ema(arrays['close'], periods['ema_short'])
        indicators['ema_long'] = self.ema(arrays['close'], periods['ema_long'])
        
        # Oscillateurs
        indicators['rsi'] = self.rsi(arrays['close'], periods['rsi'])
        
        # Volatilité
        indicators['atr'] = self.atr(arrays['high'], arrays['low'], arrays['close'], periods['atr'])
        
        # Bollinger Bands
        bb_upper, bb_middle, bb_lower = self.bollinger_bands(arrays['close'], periods['bb'])
        indicators['bb_upper'] = bb_upper
        indicators['bb_middle'] = bb_middle
        indicators['bb_lower'] = bb_lower
        
        # MACD
        macd_line, signal_line, histogram = self.macd(
            arrays['close'], periods['macd_fast'], periods['macd_slow'], periods['macd_signal']
        )
        indicators['macd'] = macd_line
        indicators['macd_signal'] = signal_line
        indicators['macd_histogram'] = histogram
        
        # Stochastic
        stoch_k, stoch_d = self.stochastic(arrays['high'], arrays['low'], arrays['close'])
        indicators['stoch_k'] = stoch_k
        indicators['stoch_d'] = stoch_d
        
        # ADX
        adx_values, di_plus, di_minus = self.adx(arrays['high'], arrays['low'], arrays['close'])
        indicators['adx'] = adx_values
        indicators['di_plus'] = di_plus
        indicators['di_minus'] = di_minus
        
        return indicators
        
    def get_latest_values(self, indicators: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Récupère les dernières valeurs de tous les indicateurs"""
        latest = {}
        
        for name, values in indicators.items():
            if len(values) > 0 and not np.isnan(values[-1]):
                latest[name] = float(values[-1])
            else:
                latest[name] = None
                
        return latest


# Instance globale des indicateurs techniques
technical_indicators = TechnicalIndicators()
