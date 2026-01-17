"""
Stratégie Support/Résistance dynamique avec Bollinger Bands et ATR
Détecte les rebonds et cassures de niveaux clés
"""

import asyncio
from typing import Dict, List, Optional, Any, Union, Tuple
from datetime import datetime, timedelta
from decimal import Decimal
import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, Signal, InsufficientDataError
from strategies.technical_indicators import technical_indicators
from data_collection.data_structures import Candle, Tick
from config.strategies_config import SUPPORT_RESISTANCE_CONFIG


class DynamicSupportResistanceStrategy(BaseStrategy):
    """
    Stratégie Support/Résistance dynamique
    
    Fonctionnalités:
    1. Détection automatique des niveaux S/R
    2. Identification des rebonds et cassures
    3. Confirmation avec Bollinger Bands
    4. Stops dynamiques basés sur ATR
    5. Adaptation aux conditions de marché
    """
    
    def __init__(self, name: str, config: Any):
        super().__init__(name, config)
        
        # Configuration
        self.lookback_periods = config.lookback_periods
        self.touch_tolerance_percent = config.touch_tolerance_percent
        self.min_touches = config.min_touches
        self.bb_period = config.bb_period
        self.bb_std_dev = config.bb_std_dev
        self.atr_period = config.atr_period
        self.atr_multiplier = config.atr_multiplier
        
        # Timeframes requis
        self._required_timeframes = ["5m", "15m", "1h"]
        
        # Cache des niveaux S/R
        self._support_levels: Dict[str, List[Dict]] = {}
        self._resistance_levels: Dict[str, List[Dict]] = {}
        
        # Historique des signaux par niveau
        self._level_signals: Dict[str, List[Dict]] = {}
        
        # Zones de squeeze Bollinger
        self._squeeze_zones: Dict[str, bool] = {}
        
    async def initialize(self):
        """Initialise la stratégie"""
        self.logger.info(f"Initializing {self.name} strategy...")
        
        try:
            # Pré-calcule les niveaux S/R pour les symboles configurés
            await self._calculate_initial_levels()
            
            self.initialized = True
            self.logger.info(f"Strategy {self.name} initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize strategy {self.name}: {e}")
            raise
            
    async def analyze(self, market_data: Union[Candle, Tick, Dict[str, Any]]) -> Optional[Signal]:
        """
        Analyse pour détecter les opportunités S/R
        
        Args:
            market_data: Données de marché
            
        Returns:
            Signal ou None
        """
        if not self.is_active() or not isinstance(market_data, Candle):
            return None
            
        symbol = market_data.symbol
        
        try:
            # Met à jour les niveaux S/R périodiquement
            await self._update_levels_if_needed(symbol)
            
            # Analyse les conditions actuelles
            analysis_data = await self._collect_analysis_data(symbol)
            if not analysis_data:
                return None
                
            # Vérifie les opportunités de trading
            signal = await self._evaluate_trading_opportunities(symbol, market_data, analysis_data)
            
            if signal:
                self._record_signal(signal)
                self._log_signal(signal)
                
            return signal
            
        except Exception as e:
            self.logger.error(f"Error analyzing {symbol}: {e}")
            return None
            
    async def _collect_analysis_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Collecte les données d'analyse"""
        try:
            data = {}
            
            # Récupère les bougies 5m pour l'analyse principale
            candles_5m = self._get_candles(symbol, "5m", 100)
            if len(candles_5m) < 50:
                return None
                
            # Convertit en arrays pour les calculs
            arrays = technical_indicators.candles_to_arrays(candles_5m)
            
            # Calcule les indicateurs
            data["rsi"] = technical_indicators.rsi(arrays["close"], 14)
            data["atr"] = technical_indicators.atr(arrays["high"], arrays["low"], arrays["close"], self.atr_period)
            
            # Bollinger Bands
            bb_upper, bb_middle, bb_lower = technical_indicators.bollinger_bands(
                arrays["close"], self.bb_period, self.bb_std_dev
            )
            data["bb_upper"] = bb_upper
            data["bb_middle"] = bb_middle  
            data["bb_lower"] = bb_lower
            
            # Prix et volume actuels
            data["current_price"] = float(candles_5m[-1].close_price)
            data["current_volume"] = float(candles_5m[-1].volume)
            data["avg_volume"] = np.mean([float(c.volume) for c in candles_5m[-20:]])
            
            # Détecte le squeeze Bollinger
            data["bb_squeeze"] = self._detect_bollinger_squeeze(bb_upper, bb_middle, bb_lower)
            
            # Niveaux S/R actuels
            data["support_levels"] = self._support_levels.get(symbol, [])
            data["resistance_levels"] = self._resistance_levels.get(symbol, [])
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error collecting analysis data for {symbol}: {e}")
            return None
            
    async def _evaluate_trading_opportunities(
        self, 
        symbol: str, 
        current_candle: Candle, 
        analysis_data: Dict[str, Any]
    ) -> Optional[Signal]:
        """Évalue les opportunités de trading"""
        
        current_price = analysis_data["current_price"]
        
        # 1. Vérifie les rebonds sur support
        support_signal = await self._check_support_bounce(symbol, current_price, analysis_data)
        if support_signal:
            return support_signal
            
        # 2. Vérifie les rejets de résistance  
        resistance_signal = await self._check_resistance_rejection(symbol, current_price, analysis_data)
        if resistance_signal:
            return resistance_signal
            
        # 3. Vérifie les cassures de niveaux
        breakout_signal = await self._check_level_breakout(symbol, current_price, analysis_data)
        if breakout_signal:
            return breakout_signal
            
        return None
        
    async def _check_support_bounce(self, symbol: str, current_price: float, data: Dict[str, Any]) -> Optional[Signal]:
        """Vérifie les rebonds sur support"""
        try:
            support_levels = data["support_levels"]
            if not support_levels:
                return None
                
            # Trouve le support le plus proche
            nearest_support = self._find_nearest_level(current_price, support_levels)
            if not nearest_support:
                return None
                
            support_price = nearest_support["price"]
            distance_pct = abs(current_price - support_price) / support_price * 100
            
            # Vérifie la proximité du support
            if distance_pct > self.touch_tolerance_percent:
                return None
                
            # Conditions pour un rebond valide
            conditions_met = 0
            reasons = []
            
            # 1. Prix proche du support
            if distance_pct <= self.touch_tolerance_percent / 2:
                conditions_met += 1
                reasons.append(f"Near support: {support_price:.6f}")
                
            # 2. RSI en zone de survente ou neutre
            rsi = data["rsi"][-1] if len(data["rsi"]) > 0 and not np.isnan(data["rsi"][-1]) else 50
            if rsi <= 35:
                conditions_met += 1
                reasons.append(f"RSI oversold: {rsi:.1f}")
            elif rsi <= 50:
                conditions_met += 0.5
                reasons.append(f"RSI neutral: {rsi:.1f}")
                
            # 3. Volume confirmant
            volume_ratio = data["current_volume"] / data["avg_volume"]
            if volume_ratio >= 1.2:
                conditions_met += 1
                reasons.append(f"Volume confirmation: {volume_ratio:.1f}x")
                
            # 4. Bollinger Band support
            bb_lower = data["bb_lower"][-1] if len(data["bb_lower"]) > 0 and not np.isnan(data["bb_lower"][-1]) else current_price
            if current_price <= bb_lower * 1.01:  # Dans ou près de la bande basse
                conditions_met += 1
                reasons.append("Near Bollinger lower band")
                
            # 5. Force du niveau (nombre de touches)
            if nearest_support["touches"] >= self.min_touches + 1:
                conditions_met += 1
                reasons.append(f"Strong support: {nearest_support['touches']} touches")
                
            # Seuil de validation
            if conditions_met >= 2.5:
                return await self._create_support_bounce_signal(
                    symbol, current_price, nearest_support, data, conditions_met, reasons
                )
                
            return None
            
        except Exception as e:
            self.logger.error(f"Error checking support bounce: {e}")
            return None
            
    async def _check_resistance_rejection(self, symbol: str, current_price: float, data: Dict[str, Any]) -> Optional[Signal]:
        """Vérifie les rejets de résistance"""
        try:
            resistance_levels = data["resistance_levels"]
            if not resistance_levels:
                return None
                
            nearest_resistance = self._find_nearest_level(current_price, resistance_levels)
            if not nearest_resistance:
                return None
                
            resistance_price = nearest_resistance["price"]
            distance_pct = abs(current_price - resistance_price) / resistance_price * 100
            
            if distance_pct > self.touch_tolerance_percent:
                return None
                
            # Conditions pour un rejet valide
            conditions_met = 0
            reasons = []
            
            # 1. Prix proche de la résistance
            if distance_pct <= self.touch_tolerance_percent / 2:
                conditions_met += 1
                reasons.append(f"Near resistance: {resistance_price:.6f}")
                
            # 2. RSI en zone de surachat
            rsi = data["rsi"][-1] if len(data["rsi"]) > 0 and not np.isnan(data["rsi"][-1]) else 50
            if rsi >= 65:
                conditions_met += 1
                reasons.append(f"RSI overbought: {rsi:.1f}")
                
            # 3. Volume confirmant
            volume_ratio = data["current_volume"] / data["avg_volume"]
            if volume_ratio >= 1.2:
                conditions_met += 1
                reasons.append(f"Volume confirmation: {volume_ratio:.1f}x")
                
            # 4. Bollinger Band resistance
            bb_upper = data["bb_upper"][-1] if len(data["bb_upper"]) > 0 and not np.isnan(data["bb_upper"][-1]) else current_price
            if current_price >= bb_upper * 0.99:
                conditions_met += 1
                reasons.append("Near Bollinger upper band")
                
            # 5. Force du niveau
            if nearest_resistance["touches"] >= self.min_touches + 1:
                conditions_met += 1
                reasons.append(f"Strong resistance: {nearest_resistance['touches']} touches")
                
            if conditions_met >= 2.5:
                return await self._create_resistance_rejection_signal(
                    symbol, current_price, nearest_resistance, data, conditions_met, reasons
                )
                
            return None
            
        except Exception as e:
            self.logger.error(f"Error checking resistance rejection: {e}")
            return None
            
    async def _check_level_breakout(self, symbol: str, current_price: float, data: Dict[str, Any]) -> Optional[Signal]:
        """Vérifie les cassures de niveaux"""
        try:
            # Vérifie les cassures de résistance (signal d'achat)
            resistance_levels = data["resistance_levels"]
            for level in resistance_levels:
                if current_price > level["price"] * (1 + self.touch_tolerance_percent / 100):
                    # Cassure confirmée
                    breakout_signal = await self._create_breakout_signal(
                        symbol, current_price, level, "resistance", data
                    )
                    if breakout_signal:
                        return breakout_signal
                        
            # Vérifie les cassures de support (signal de vente)
            support_levels = data["support_levels"]
            for level in support_levels:
                if current_price < level["price"] * (1 - self.touch_tolerance_percent / 100):
                    # Cassure confirmée
                    breakout_signal = await self._create_breakout_signal(
                        symbol, current_price, level, "support", data
                    )
                    if breakout_signal:
                        return breakout_signal
                        
            return None
            
        except Exception as e:
            self.logger.error(f"Error checking level breakout: {e}")
            return None
            
    async def _create_support_bounce_signal(
        self, 
        symbol: str, 
        current_price: float, 
        support_level: Dict, 
        data: Dict[str, Any],
        score: float,
        reasons: List[str]
    ) -> Signal:
        """Crée un signal d'achat sur rebond de support"""
        
        # Calcule les niveaux de prix
        entry_price = Decimal(str(current_price))
        support_price = support_level["price"]
        
        # Stop-loss sous le support
        atr = data["atr"][-1] if len(data["atr"]) > 0 and not np.isnan(data["atr"][-1]) else current_price * 0.02
        stop_loss = Decimal(str(support_price - atr * self.atr_multiplier))
        
        # Take-profit vers la résistance suivante ou multiple d'ATR
        resistance_levels = data["resistance_levels"]
        next_resistance = self._find_next_resistance(current_price, resistance_levels)
        
        if next_resistance:
            take_profit = Decimal(str(next_resistance["price"] * 0.98))  # Légèrement avant
        else:
            take_profit = entry_price + Decimal(str(atr * 3))  # 3x ATR
            
        confidence = min(score / 5.0, 0.95)  # Score max 5, confidence max 95%
        
        return Signal(
            action="BUY",
            symbol=symbol,
            confidence=confidence,
            reason=f"Support bounce at {support_price:.6f}",
            timestamp=datetime.utcnow(),
            suggested_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            indicators={
                "support_level": support_price,
                "support_touches": support_level["touches"],
                "rsi": data["rsi"][-1] if len(data["rsi"]) > 0 else None,
                "atr": atr,
                "volume_ratio": data["current_volume"] / data["avg_volume"],
                "score": score
            },
            entry_conditions=reasons,
            risk_score=self._calculate_risk_score(data, "support_bounce")
        )
        
    async def _create_resistance_rejection_signal(
        self, 
        symbol: str, 
        current_price: float, 
        resistance_level: Dict, 
        data: Dict[str, Any],
        score: float,
        reasons: List[str]
    ) -> Signal:
        """Crée un signal de vente sur rejet de résistance"""
        
        entry_price = Decimal(str(current_price))
        resistance_price = resistance_level["price"]
        
        # Stop-loss au-dessus de la résistance
        atr = data["atr"][-1] if len(data["atr"]) > 0 and not np.isnan(data["atr"][-1]) else current_price * 0.02
        stop_loss = Decimal(str(resistance_price + atr * self.atr_multiplier))
        
        # Take-profit vers le support suivant
        support_levels = data["support_levels"]
        next_support = self._find_next_support(current_price, support_levels)
        
        if next_support:
            take_profit = Decimal(str(next_support["price"] * 1.02))  # Légèrement après
        else:
            take_profit = entry_price - Decimal(str(atr * 3))
            
        confidence = min(score / 5.0, 0.95)
        
        return Signal(
            action="SELL",
            symbol=symbol,
            confidence=confidence,
            reason=f"Resistance rejection at {resistance_price:.6f}",
            timestamp=datetime.utcnow(),
            suggested_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            indicators={
                "resistance_level": resistance_price,
                "resistance_touches": resistance_level["touches"],
                "rsi": data["rsi"][-1] if len(data["rsi"]) > 0 else None,
                "atr": atr,
                "volume_ratio": data["current_volume"] / data["avg_volume"],
                "score": score
            },
            entry_conditions=reasons,
            risk_score=self._calculate_risk_score(data, "resistance_rejection")
        )
        
    async def _create_breakout_signal(
        self, 
        symbol: str, 
        current_price: float, 
        level: Dict, 
        level_type: str, 
        data: Dict[str, Any]
    ) -> Optional[Signal]:
        """Crée un signal de cassure"""
        
        # Validation de la cassure
        volume_ratio = data["current_volume"] / data["avg_volume"]
        if volume_ratio < 1.5:  # Volume insuffisant
            return None
            
        level_price = level["price"]
        atr = data["atr"][-1] if len(data["atr"]) > 0 and not np.isnan(data["atr"][-1]) else current_price * 0.02
        
        if level_type == "resistance":
            # Cassure de résistance = signal d'achat
            action = "BUY"
            entry_price = Decimal(str(current_price))
            stop_loss = Decimal(str(level_price - atr))  # Retour sous l'ancien niveau
            take_profit = entry_price + Decimal(str(atr * 4))  # 4x ATR
            reason = f"Resistance breakout at {level_price:.6f}"
            
        else:
            # Cassure de support = signal de vente
            action = "SELL"
            entry_price = Decimal(str(current_price))
            stop_loss = Decimal(str(level_price + atr))  # Retour au-dessus de l'ancien niveau
            take_profit = entry_price - Decimal(str(atr * 4))
            reason = f"Support breakdown at {level_price:.6f}"
            
        # Confidence basée sur la force de la cassure et le volume
        breakout_strength = abs(current_price - level_price) / level_price * 100
        confidence = min(0.6 + (breakout_strength * 10) + (volume_ratio * 0.1), 0.95)
        
        return Signal(
            action=action,
            symbol=symbol,
            confidence=confidence,
            reason=reason,
            timestamp=datetime.utcnow(),
            suggested_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            indicators={
                "level_price": level_price,
                "level_type": level_type,
                "level_touches": level["touches"],
                "breakout_strength": breakout_strength,
                "volume_ratio": volume_ratio,
                "atr": atr
            },
            entry_conditions=[
                f"{level_type.capitalize()} breakout",
                f"Volume confirmation: {volume_ratio:.1f}x",
                f"Breakout strength: {breakout_strength:.2f}%"
            ],
            risk_score=self._calculate_risk_score(data, "breakout")
        )
        
    def _find_nearest_level(self, price: float, levels: List[Dict]) -> Optional[Dict]:
        """Trouve le niveau le plus proche"""
        if not levels:
            return None
            
        nearest = None
        min_distance = float('inf')
        
        for level in levels:
            distance = abs(price - level["price"])
            if distance < min_distance:
                min_distance = distance
                nearest = level
                
        return nearest
        
    def _find_next_resistance(self, price: float, resistance_levels: List[Dict]) -> Optional[Dict]:
        """Trouve la prochaine résistance au-dessus du prix"""
        valid_levels = [l for l in resistance_levels if l["price"] > price]
        
        if not valid_levels:
            return None
            
        return min(valid_levels, key=lambda x: x["price"])
        
    def _find_next_support(self, price: float, support_levels: List[Dict]) -> Optional[Dict]:
        """Trouve le prochain support en-dessous du prix"""
        valid_levels = [l for l in support_levels if l["price"] < price]
        
        if not valid_levels:
            return None
            
        return max(valid_levels, key=lambda x: x["price"])
        
    def _detect_bollinger_squeeze(self, bb_upper: np.ndarray, bb_middle: np.ndarray, bb_lower: np.ndarray) -> bool:
        """Détecte un squeeze des bandes de Bollinger"""
        if len(bb_upper) < 20:
            return False
            
        # Calcule la largeur des bandes
        recent_widths = []
        for i in range(-10, 0):  # 10 dernières périodes
            if not (np.isnan(bb_upper[i]) or np.isnan(bb_lower[i]) or np.isnan(bb_middle[i])):
                width = (bb_upper[i] - bb_lower[i]) / bb_middle[i]
                recent_widths.append(width)
                
        if len(recent_widths) < 5:
            return False
            
        avg_width = np.mean(recent_widths)
        return avg_width < self.config.bb_squeeze_threshold  # Squeeze si largeur < 1%
        
    def _calculate_risk_score(self, data: Dict[str, Any], signal_type: str) -> float:
        """Calcule le score de risque"""
        risk = 0.0
        
        # RSI extrême
        rsi = data.get("rsi", [50])[-1] if data.get("rsi") is not None else 50
        if rsi > 80 or rsi < 20:
            risk += 0.3
            
        # Volume faible
        volume_ratio = data["current_volume"] / data["avg_volume"]
        if volume_ratio < 0.8:
            risk += 0.2
            
        # Squeeze Bollinger (volatilité faible = risque de faux signaux)
        if data.get("bb_squeeze", False):
            risk += 0.2
            
        # Breakouts sont plus risqués
        if signal_type == "breakout":
            risk += 0.1
            
        return min(risk, 1.0)
        
    async def _calculate_initial_levels(self):
        """Calcule les niveaux S/R initiaux"""
        # Cette méthode serait appelée à l'initialisation
        # pour calculer les niveaux sur l'historique récent
        pass
        
    async def _update_levels_if_needed(self, symbol: str):
        """Met à jour les niveaux S/R si nécessaire"""
        # Mise à jour périodique des niveaux (ex: toutes les heures)
        if symbol not in self._support_levels:
            await self._calculate_support_resistance_levels(symbol)
            
    async def _calculate_support_resistance_levels(self, symbol: str):
        """Calcule les niveaux de support et résistance"""
        try:
            # Récupère l'historique sur plusieurs timeframes
            candles_5m = self._get_candles(symbol, "5m", self.lookback_periods)
            candles_1h = self._get_candles(symbol, "1h", self.lookback_periods // 12)
            
            if len(candles_5m) < 50 or len(candles_1h) < 10:
                return
                
            # Combine les niveaux de différents timeframes
            all_levels = []
            
            # Niveaux du 5m
            levels_5m = self._find_pivot_levels(candles_5m, window=5)
            all_levels.extend(levels_5m)
            
            # Niveaux du 1h (plus de poids)
            levels_1h = self._find_pivot_levels(candles_1h, window=3)
            for level in levels_1h:
                level["touches"] *= 2  # Double le poids
            all_levels.extend(levels_1h)
            
            # Sépare supports et résistances
            current_price = float(candles_5m[-1].close_price)
            
            supports = [l for l in all_levels if l["price"] < current_price and l["type"] == "support"]
            resistances = [l for l in all_levels if l["price"] > current_price and l["type"] == "resistance"]
            
            # Filtre et consolide les niveaux proches
            self._support_levels[symbol] = self._consolidate_levels(supports)
            self._resistance_levels[symbol] = self._consolidate_levels(resistances)
            
            self.logger.debug(
                f"Updated S/R levels for {symbol}: {len(self._support_levels[symbol])} supports, "
                f"{len(self._resistance_levels[symbol])} resistances"
            )
            
        except Exception as e:
            self.logger.error(f"Error calculating S/R levels for {symbol}: {e}")
            
    def _find_pivot_levels(self, candles: List[Candle], window: int = 5) -> List[Dict]:
        """Trouve les niveaux pivots (pics et creux)"""
        levels = []
        
        if len(candles) < window * 2 + 1:
            return levels
            
        highs = [float(c.high_price) for c in candles]
        lows = [float(c.low_price) for c in candles]
        
        # Trouve les pics (résistances potentielles)
        for i in range(window, len(highs) - window):
            if highs[i] == max(highs[i-window:i+window+1]):
                level = {
                    "price": highs[i],
                    "type": "resistance",
                    "touches": self._count_touches(highs + lows, highs[i]),
                    "timestamp": candles[i].open_time,
                    "strength": self._calculate_level_strength(candles, i, "high")
                }
                levels.append(level)
                
        # Trouve les creux (supports potentiels)
        for i in range(window, len(lows) - window):
            if lows[i] == min(lows[i-window:i+window+1]):
                level = {
                    "price": lows[i],
                    "type": "support", 
                    "touches": self._count_touches(highs + lows, lows[i]),
                    "timestamp": candles[i].open_time,
                    "strength": self._calculate_level_strength(candles, i, "low")
                }
                levels.append(level)
                
        return levels
        
    def _count_touches(self, prices: List[float], level_price: float) -> int:
        """Compte les touches d'un niveau"""
        tolerance = level_price * self.touch_tolerance_percent / 100
        
        touches = 0
        for price in prices:
            if abs(price - level_price) <= tolerance:
                touches += 1
                
        return touches
        
    def _calculate_level_strength(self, candles: List[Candle], index: int, level_type: str) -> float:
        """Calcule la force d'un niveau"""
        if index < 5 or index >= len(candles) - 5:
            return 0.5
            
        # Facteurs de force:
        # 1. Volume au niveau
        # 2. Réaction du prix
        # 3. Nombre de retests
        
        strength = 0.5  # Force de base
        
        # Volume
        volume_at_level = float(candles[index].volume)
        avg_volume = np.mean([float(c.volume) for c in candles[max(0, index-10):index+10]])
        
        if volume_at_level > avg_volume * 1.5:
            strength += 0.2
            
        # Réaction du prix (taille des mèches)
        candle = candles[index]
        if level_type == "high":
            wick_size = float(candle.high_price - max(candle.open_price, candle.close_price))
            body_size = abs(float(candle.close_price - candle.open_price))
        else:
            wick_size = float(min(candle.open_price, candle.close_price) - candle.low_price)
            body_size = abs(float(candle.close_price - candle.open_price))
            
        if body_size > 0 and wick_size / body_size > 1.5:
            strength += 0.2
            
        return min(strength, 1.0)
        
    def _consolidate_levels(self, levels: List[Dict]) -> List[Dict]:
        """Consolide les niveaux proches"""
        if not levels:
            return []
            
        # Trie par prix
        levels.sort(key=lambda x: x["price"])
        
        consolidated = []
        current_group = [levels[0]]
        
        for level in levels[1:]:
            # Vérifie si le niveau est proche du groupe actuel
            group_price = np.mean([l["price"] for l in current_group])
            distance_pct = abs(level["price"] - group_price) / group_price * 100
            
            if distance_pct <= self.touch_tolerance_percent:
                current_group.append(level)
            else:
                # Consolide le groupe actuel
                consolidated_level = self._merge_level_group(current_group)
                consolidated.append(consolidated_level)
                current_group = [level]
                
        # Ajoute le dernier groupe
        if current_group:
            consolidated_level = self._merge_level_group(current_group)
            consolidated.append(consolidated_level)
            
        # Filtre par nombre de touches minimum
        return [l for l in consolidated if l["touches"] >= self.min_touches]
        
    def _merge_level_group(self, group: List[Dict]) -> Dict:
        """Fusionne un groupe de niveaux proches"""
        if len(group) == 1:
            return group[0]
            
        # Prix moyen pondéré par la force
        weights = [l["strength"] for l in group]
        weighted_price = np.average([l["price"] for l in group], weights=weights)
        
        # Cumule les touches
        total_touches = sum(l["touches"] for l in group)
        
        # Force maximale
        max_strength = max(l["strength"] for l in group)
        
        # Timestamp le plus récent
        latest_timestamp = max(l["timestamp"] for l in group)
        
        return {
            "price": weighted_price,
            "type": group[0]["type"],
            "touches": total_touches,
            "timestamp": latest_timestamp,
            "strength": max_strength
        }
        
    def get_status(self) -> Dict[str, Any]:
        """Retourne le statut détaillé de la stratégie"""
        status = super().get_status()
        
        total_support_levels = sum(len(levels) for levels in self._support_levels.values())
        total_resistance_levels = sum(len(levels) for levels in self._resistance_levels.values())
        
        status.update({
            "support_levels_count": total_support_levels,
            "resistance_levels_count": total_resistance_levels,
            "symbols_tracked": len(self._support_levels),
            "config": {
                "lookback_periods": self.lookback_periods,
                "touch_tolerance_percent": self.touch_tolerance_percent,
                "min_touches": self.min_touches,
                "atr_period": self.atr_period,
                "atr_multiplier": self.atr_multiplier
            }
        })
        
        return status
