"""
Stratégie Mean Reversion Dynamique
Exploite les retours vers la moyenne avec EMA/RSI et Bollinger Bands
"""

import asyncio
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from decimal import Decimal
import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, Signal, InsufficientDataError
from strategies.technical_indicators import technical_indicators
from data_collection.data_structures import Candle, Tick
from config.strategies_config import MEAN_REVERSION_CONFIG


class MeanReversionDynamicStrategy(BaseStrategy):
    """
    Stratégie Mean Reversion Dynamique
    
    Principe:
    1. Détecte les écarts excessifs par rapport à la moyenne
    2. Utilise RSI pour confirmer les extremes
    3. Bollinger Bands pour mesurer la volatilité
    4. EMA pour la direction générale de la tendance
    5. Volume pour confirmation
    """
    
    def __init__(self, name: str, config: Any):
        super().__init__(name, config)
        
        # Configuration
        self.ema_short = config.ema_short
        self.ema_long = config.ema_long
        self.sma_baseline = config.sma_baseline
        self.rsi_period = config.rsi_period
        self.rsi_oversold = config.rsi_oversold
        self.rsi_overbought = config.rsi_overbought
        self.bb_period = config.bb_period
        self.bb_std_dev = config.bb_std_dev
        self.extreme_band_multiplier = config.extreme_band_multiplier
        self.profit_target_percent = config.profit_target_percent
        self.max_hold_time_hours = config.max_hold_time_hours
        self.require_volume_confirmation = config.require_volume_confirmation
        self.volume_threshold_multiplier = config.volume_threshold_multiplier
        self.mean_reversion_threshold = config.mean_reversion_threshold
        
        # Timeframes requis
        self._required_timeframes = ["5m", "15m"]
        
        # État interne
        self._position_timers: Dict[str, datetime] = {}
        self._last_signals: Dict[str, datetime] = {}
        self._mean_levels: Dict[str, Decimal] = {}
        
        # Métriques de performance
        self._reversion_success_rate = 0.0
        self._avg_reversion_time = 0.0
        
    async def initialize(self):
        """Initialise la stratégie"""
        self.logger.info(f"Initializing {self.name} strategy...")
        
        try:
            # Calcule les niveaux de moyenne initiaux
            await self._calculate_initial_mean_levels()
            
            self.initialized = True
            self.logger.info(f"Strategy {self.name} initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize strategy {self.name}: {e}")
            raise
            
    async def analyze(self, market_data: Union[Candle, Tick, Dict[str, Any]]) -> Optional[Signal]:
        """
        Analyse pour mean reversion
        
        Args:
            market_data: Données de marché
            
        Returns:
            Signal ou None
        """
        if not self.is_active() or not isinstance(market_data, Candle):
            return None
            
        symbol = market_data.symbol
        
        try:
            # Vérifie si on doit sortir des positions existantes
            exit_signal = await self._check_position_exit(symbol, market_data)
            if exit_signal:
                return exit_signal
                
            # Collecte les données d'analyse
            analysis_data = await self._collect_mean_reversion_data(symbol)
            if not analysis_data:
                return None
                
            # Détecte les opportunités de mean reversion
            signal = await self._evaluate_mean_reversion_opportunity(symbol, market_data, analysis_data)
            
            if signal:
                self._record_signal(signal)
                self._update_signal_timing(symbol)
                self._log_signal(signal)
                
            return signal
            
        except Exception as e:
            self.logger.error(f"Error analyzing mean reversion for {symbol}: {e}")
            return None
            
    async def _collect_mean_reversion_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Collecte les données pour l'analyse mean reversion"""
        try:
            data = {}
            
            # Bougies 5m (analyse principale)
            candles_5m = self._get_candles(symbol, "5m", 100)
            if len(candles_5m) < 50:
                return None
                
            # Bougies 15m (confirmation de tendance)
            candles_15m = self._get_candles(symbol, "15m", 50)
            if len(candles_15m) < 30:
                return None
                
            # Convertit en arrays
            arrays_5m = technical_indicators.candles_to_arrays(candles_5m)
            arrays_15m = technical_indicators.candles_to_arrays(candles_15m)
            
            # Moyennes mobiles sur 5m
            data["ema_short"] = technical_indicators.ema(arrays_5m["close"], self.ema_short)
            data["ema_long"] = technical_indicators.ema(arrays_5m["close"], self.ema_long)
            data["sma_baseline"] = technical_indicators.sma(arrays_5m["close"], self.sma_baseline)
            
            # RSI
            data["rsi_5m"] = technical_indicators.rsi(arrays_5m["close"], self.rsi_period)
            data["rsi_15m"] = technical_indicators.rsi(arrays_15m["close"], self.rsi_period)
            
            # Bollinger Bands
            bb_upper, bb_middle, bb_lower = technical_indicators.bollinger_bands(
                arrays_5m["close"], self.bb_period, self.bb_std_dev
            )
            data["bb_upper"] = bb_upper
            data["bb_middle"] = bb_middle
            data["bb_lower"] = bb_lower
            
            # Bandes extrêmes pour mean reversion
            extreme_std = self.bb_std_dev * self.extreme_band_multiplier
            bb_extreme_upper, _, bb_extreme_lower = technical_indicators.bollinger_bands(
                arrays_5m["close"], self.bb_period, extreme_std
            )
            data["bb_extreme_upper"] = bb_extreme_upper
            data["bb_extreme_lower"] = bb_extreme_lower
            
            # Prix et volume actuels
            data["current_price"] = float(candles_5m[-1].close_price)
            data["current_volume"] = float(candles_5m[-1].volume)
            data["avg_volume"] = np.mean([float(c.volume) for c in candles_5m[-20:]])
            
            # Distance par rapport aux moyennes
            current_price = data["current_price"]
            
            if len(data["sma_baseline"]) > 0 and not np.isnan(data["sma_baseline"][-1]):
                baseline = data["sma_baseline"][-1]
                data["distance_from_baseline_percent"] = ((current_price - baseline) / baseline) * 100
            else:
                data["distance_from_baseline_percent"] = 0
                
            # État des bandes
            if (len(data["bb_upper"]) > 0 and len(data["bb_lower"]) > 0 and
                not np.isnan(data["bb_upper"][-1]) and not np.isnan(data["bb_lower"][-1])):
                
                bb_upper_val = data["bb_upper"][-1]
                bb_lower_val = data["bb_lower"][-1]
                bb_middle_val = data["bb_middle"][-1] if len(data["bb_middle"]) > 0 and not np.isnan(data["bb_middle"][-1]) else current_price
                
                data["bb_position"] = self._calculate_bb_position(current_price, bb_upper_val, bb_middle_val, bb_lower_val)
                data["bb_width_percent"] = ((bb_upper_val - bb_lower_val) / bb_middle_val) * 100
            else:
                data["bb_position"] = 0.5  # Position neutre
                data["bb_width_percent"] = 4.0  # Largeur par défaut
                
            # Tendance générale (15m)
            if len(data["ema_short"]) > 5 and len(data["ema_long"]) > 5:
                ema_short_trend = data["ema_short"][-1] > data["ema_short"][-5]
                ema_long_trend = data["ema_long"][-1] > data["ema_long"][-5]
                data["overall_trend"] = "bullish" if ema_short_trend and ema_long_trend else "bearish" if not ema_short_trend and not ema_long_trend else "neutral"
            else:
                data["overall_trend"] = "neutral"
                
            return data
            
        except Exception as e:
            self.logger.error(f"Error collecting mean reversion data for {symbol}: {e}")
            return None
            
    async def _evaluate_mean_reversion_opportunity(
        self, 
        symbol: str, 
        current_candle: Candle, 
        data: Dict[str, Any]
    ) -> Optional[Signal]:
        """Évalue les opportunités de mean reversion"""
        
        current_price = data["current_price"]
        
        # 1. Vérifie les conditions d'oversold (signal d'achat)
        buy_signal = await self._check_oversold_conditions(symbol, current_price, data)
        if buy_signal:
            return buy_signal
            
        # 2. Vérifie les conditions d'overbought (signal de vente)
        sell_signal = await self._check_overbought_conditions(symbol, current_price, data)
        if sell_signal:
            return sell_signal
            
        return None
        
    async def _check_oversold_conditions(self, symbol: str, current_price: float, data: Dict[str, Any]) -> Optional[Signal]:
        """Vérifie les conditions de survente pour un signal d'achat"""
        try:
            conditions_score = 0.0
            reasons = []
            
            # 1. RSI en zone de survente
            rsi_5m = data["rsi_5m"][-1] if len(data["rsi_5m"]) > 0 and not np.isnan(data["rsi_5m"][-1]) else 50
            rsi_15m = data["rsi_15m"][-1] if len(data["rsi_15m"]) > 0 and not np.isnan(data["rsi_15m"][-1]) else 50
            
            if rsi_5m <= self.rsi_oversold:
                conditions_score += 1.0
                reasons.append(f"RSI 5m oversold: {rsi_5m:.1f}")
                
                if rsi_15m <= self.rsi_oversold + 5:  # Confirmation sur 15m
                    conditions_score += 0.5
                    reasons.append(f"RSI 15m confirmation: {rsi_15m:.1f}")
                    
            # 2. Prix sous la bande Bollinger extrême
            if (len(data["bb_extreme_lower"]) > 0 and not np.isnan(data["bb_extreme_lower"][-1]) and
                current_price <= data["bb_extreme_lower"][-1]):
                conditions_score += 1.5
                reasons.append("Price below extreme lower Bollinger band")
                
            # 3. Distance excessive de la baseline
            distance_baseline = data["distance_from_baseline_percent"]
            if distance_baseline <= -3.0:  # 3% sous la baseline
                conditions_score += 1.0
                reasons.append(f"Price {distance_baseline:.1f}% below baseline")
                
            # 4. Position dans les Bollinger Bands
            bb_position = data["bb_position"]
            if bb_position <= 0.1:  # Dans les 10% inférieurs
                conditions_score += 0.5
                reasons.append("Price in lower 10% of Bollinger range")
                
            # 5. Volume de confirmation
            if self.require_volume_confirmation:
                volume_ratio = data["current_volume"] / data["avg_volume"]
                if volume_ratio >= self.volume_threshold_multiplier:
                    conditions_score += 0.5
                    reasons.append(f"Volume confirmation: {volume_ratio:.1f}x")
                else:
                    conditions_score -= 0.5  # Pénalité si pas de volume
                    
            # 6. Tendance générale favorable
            if data["overall_trend"] in ["bullish", "neutral"]:
                conditions_score += 0.5
                reasons.append(f"Favorable trend: {data['overall_trend']}")
                
            # Seuil de déclenchement
            if conditions_score >= 2.5:
                return await self._create_mean_reversion_signal(
                    symbol, "BUY", current_price, data, conditions_score, reasons
                )
                
            return None
            
        except Exception as e:
            self.logger.error(f"Error checking oversold conditions: {e}")
            return None
            
    async def _check_overbought_conditions(self, symbol: str, current_price: float, data: Dict[str, Any]) -> Optional[Signal]:
        """Vérifie les conditions de surachat pour un signal de vente"""
        try:
            conditions_score = 0.0
            reasons = []
            
            # 1. RSI en zone de surachat
            rsi_5m = data["rsi_5m"][-1] if len(data["rsi_5m"]) > 0 and not np.isnan(data["rsi_5m"][-1]) else 50
            rsi_15m = data["rsi_15m"][-1] if len(data["rsi_15m"]) > 0 and not np.isnan(data["rsi_15m"][-1]) else 50
            
            if rsi_5m >= self.rsi_overbought:
                conditions_score += 1.0
                reasons.append(f"RSI 5m overbought: {rsi_5m:.1f}")
                
                if rsi_15m >= self.rsi_overbought - 5:  # Confirmation sur 15m
                    conditions_score += 0.5
                    reasons.append(f"RSI 15m confirmation: {rsi_15m:.1f}")
                    
            # 2. Prix au-dessus de la bande Bollinger extrême
            if (len(data["bb_extreme_upper"]) > 0 and not np.isnan(data["bb_extreme_upper"][-1]) and
                current_price >= data["bb_extreme_upper"][-1]):
                conditions_score += 1.5
                reasons.append("Price above extreme upper Bollinger band")
                
            # 3. Distance excessive de la baseline
            distance_baseline = data["distance_from_baseline_percent"]
            if distance_baseline >= 3.0:  # 3% au-dessus de la baseline
                conditions_score += 1.0
                reasons.append(f"Price {distance_baseline:.1f}% above baseline")
                
            # 4. Position dans les Bollinger Bands
            bb_position = data["bb_position"]
            if bb_position >= 0.9:  # Dans les 10% supérieurs
                conditions_score += 0.5
                reasons.append("Price in upper 10% of Bollinger range")
                
            # 5. Volume de confirmation
            if self.require_volume_confirmation:
                volume_ratio = data["current_volume"] / data["avg_volume"]
                if volume_ratio >= self.volume_threshold_multiplier:
                    conditions_score += 0.5
                    reasons.append(f"Volume confirmation: {volume_ratio:.1f}x")
                else:
                    conditions_score -= 0.5
                    
            # 6. Tendance générale favorable
            if data["overall_trend"] in ["bearish", "neutral"]:
                conditions_score += 0.5
                reasons.append(f"Favorable trend: {data['overall_trend']}")
                
            # Seuil de déclenchement
            if conditions_score >= 2.5:
                return await self._create_mean_reversion_signal(
                    symbol, "SELL", current_price, data, conditions_score, reasons
                )
                
            return None
            
        except Exception as e:
            self.logger.error(f"Error checking overbought conditions: {e}")
            return None
            
    async def _create_mean_reversion_signal(
        self, 
        symbol: str, 
        action: str, 
        current_price: float, 
        data: Dict[str, Any],
        score: float,
        reasons: List[str]
    ) -> Signal:
        """Crée un signal de mean reversion"""
        
        entry_price = Decimal(str(current_price))
        baseline = data["sma_baseline"][-1] if len(data["sma_baseline"]) > 0 and not np.isnan(data["sma_baseline"][-1]) else current_price
        
        if action == "BUY":
            # Target vers la moyenne
            target_price = baseline
            take_profit = entry_price + (Decimal(str(target_price)) - entry_price) * Decimal(str(self.mean_reversion_threshold))
            
            # Stop-loss sous le plus bas récent ou bande extrême
            bb_extreme_lower = data["bb_extreme_lower"][-1] if len(data["bb_extreme_lower"]) > 0 and not np.isnan(data["bb_extreme_lower"][-1]) else current_price * 0.98
            stop_loss = min(entry_price * Decimal("0.98"), Decimal(str(bb_extreme_lower * 0.995)))
            
        else:  # SELL
            # Target vers la moyenne
            target_price = baseline
            take_profit = entry_price - (entry_price - Decimal(str(target_price))) * Decimal(str(self.mean_reversion_threshold))
            
            # Stop-loss au-dessus du plus haut récent ou bande extrême
            bb_extreme_upper = data["bb_extreme_upper"][-1] if len(data["bb_extreme_upper"]) > 0 and not np.isnan(data["bb_extreme_upper"][-1]) else current_price * 1.02
            stop_loss = max(entry_price * Decimal("1.02"), Decimal(str(bb_extreme_upper * 1.005)))
            
        # Take-profit alternatif basé sur le pourcentage
        profit_target_tp = entry_price * (1 + Decimal(str(self.profit_target_percent / 100))) if action == "BUY" else entry_price * (1 - Decimal(str(self.profit_target_percent / 100)))
        
        # Utilise le plus proche
        if action == "BUY":
            take_profit = min(take_profit, profit_target_tp)
        else:
            take_profit = max(take_profit, profit_target_tp)
            
        confidence = min(score / 4.0, 0.95)  # Score max 4, confidence max 95%
        
        signal = Signal(
            action=action,
            symbol=symbol,
            confidence=confidence,
            reason=f"Mean reversion {action.lower()} (score: {score:.1f})",
            timestamp=datetime.utcnow(),
            suggested_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            indicators={
                "rsi_5m": data["rsi_5m"][-1] if len(data["rsi_5m"]) > 0 else None,
                "rsi_15m": data["rsi_15m"][-1] if len(data["rsi_15m"]) > 0 else None,
                "baseline_distance_percent": data["distance_from_baseline_percent"],
                "bb_position": data["bb_position"],
                "bb_width_percent": data["bb_width_percent"],
                "overall_trend": data["overall_trend"],
                "volume_ratio": data["current_volume"] / data["avg_volume"],
                "score": score,
                "target_price": float(baseline)
            },
            entry_conditions=reasons,
            risk_score=self._calculate_risk_score(data, action)
        )
        
        return signal
        
    async def _check_position_exit(self, symbol: str, current_candle: Candle) -> Optional[Signal]:
        """Vérifie s'il faut sortir d'une position existante"""
        try:
            # Vérifie si on a une position ouverte avec timer
            if symbol in self._position_timers:
                position_time = self._position_timers[symbol]
                time_held = datetime.utcnow() - position_time
                
                # Sortie par timeout
                if time_held.total_seconds() / 3600 >= self.max_hold_time_hours:
                    del self._position_timers[symbol]
                    
                    return Signal(
                        action="SELL",  # Simplifié - on assume qu'on était long
                        symbol=symbol,
                        confidence=0.8,
                        reason=f"Position timeout after {self.max_hold_time_hours}h",
                        timestamp=datetime.utcnow(),
                        suggested_price=current_candle.close_price
                    )
                    
            return None
            
        except Exception as e:
            self.logger.error(f"Error checking position exit: {e}")
            return None
            
    def _calculate_bb_position(self, price: float, upper: float, middle: float, lower: float) -> float:
        """Calcule la position relative dans les bandes de Bollinger (0-1)"""
        if upper == lower:
            return 0.5
            
        position = (price - lower) / (upper - lower)
        return max(0.0, min(1.0, position))
        
    def _calculate_risk_score(self, data: Dict[str, Any], action: str) -> float:
        """Calcule le score de risque"""
        risk = 0.0
        
        # 1. Volatilité des Bollinger Bands
        bb_width = data["bb_width_percent"]
        if bb_width > 8:  # Volatilité élevée
            risk += 0.3
        elif bb_width < 2:  # Volatilité très faible
            risk += 0.2
            
        # 2. Volume faible
        volume_ratio = data["current_volume"] / data["avg_volume"]
        if volume_ratio < 0.7:
            risk += 0.2
            
        # 3. Tendance contraire
        if ((action == "BUY" and data["overall_trend"] == "bearish") or
            (action == "SELL" and data["overall_trend"] == "bullish")):
            risk += 0.3
            
        # 4. Position extrême dans les bandes
        bb_position = data["bb_position"]
        if bb_position < 0.05 or bb_position > 0.95:
            risk += 0.2  # Très extrême peut être risqué
            
        return min(risk, 1.0)
        
    def _update_signal_timing(self, symbol: str):
        """Met à jour le timing du signal"""
        self._last_signals[symbol] = datetime.utcnow()
        # En mean reversion, on démarre le timer de position
        self._position_timers[symbol] = datetime.utcnow()
        
    async def _calculate_initial_mean_levels(self):
        """Calcule les niveaux de moyenne initiaux"""
        # Cette méthode serait utilisée pour pré-calculer les niveaux de référence
        pass
        
    def on_config_updated(self, old_config: Any, new_config: Any):
        """Réagit aux changements de configuration"""
        self.ema_short = new_config.ema_short
        self.ema_long = new_config.ema_long
        self.sma_baseline = new_config.sma_baseline
        self.rsi_period = new_config.rsi_period
        self.rsi_oversold = new_config.rsi_oversold
        self.rsi_overbought = new_config.rsi_overbought
        self.profit_target_percent = new_config.profit_target_percent
        
        self.logger.info(f"Configuration updated for {self.name}")
        
    def get_status(self) -> Dict[str, Any]:
        """Retourne le statut détaillé de la stratégie"""
        status = super().get_status()
        
        status.update({
            "active_position_timers": len(self._position_timers),
            "symbols_with_recent_signals": len([
                s for s, t in self._last_signals.items() 
                if (datetime.utcnow() - t).total_seconds() < 3600
            ]),
            "mean_reversion_success_rate": self._reversion_success_rate,
            "avg_reversion_time_hours": self._avg_reversion_time,
            "config": {
                "ema_short": self.ema_short,
                "ema_long": self.ema_long,
                "sma_baseline": self.sma_baseline,
                "rsi_oversold": self.rsi_oversold,
                "rsi_overbought": self.rsi_overbought,
                "profit_target_percent": self.profit_target_percent,
                "max_hold_time_hours": self.max_hold_time_hours
            }
        })
        
        return status
