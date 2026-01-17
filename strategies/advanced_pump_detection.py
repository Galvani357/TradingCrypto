"""
Stratégie de détection de pumps avancée
Détecte les hausses de prix soudaines avec validation multi-critères
"""

import asyncio
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from decimal import Decimal
import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, Signal, InsufficientDataError
from data_collection.data_structures import Candle, Tick
from config.strategies_config import PUMP_DETECTION_CONFIG
from strategies.technical_indicators import technical_indicators


class AdvancedPumpDetectionStrategy(BaseStrategy):
    """
    Stratégie de détection de pumps avec analyse multi-layers
    
    Critères de détection:
    1. Spike de volume (>3x moyenne)
    2. Hausse de prix significative (>5%)
    3. Validation RSI (pas de surachat extrême)
    4. Cassure bande Bollinger haute
    5. Confirmation par plusieurs timeframes
    """
    
    def __init__(self, name: str, config: Any):
        super().__init__(name, config)
        
        # Configuration spécifique avec valeurs par défaut
        self.volume_spike_threshold = getattr(config, 'volume_spike_threshold', 3.0)
        self.price_spike_threshold = getattr(config, 'price_spike_threshold', 5.0)
        self.time_window_minutes = getattr(config, 'time_window_minutes', 5)
        self.rsi_max_threshold = getattr(config, 'rsi_max_threshold', 85.0)
        
        # Timeframes analysés
        self._required_timeframes = ["1m", "5m", "15m"]
        
        # État interne
        self._pump_candidates: Dict[str, Dict] = {}
        self._volume_baselines: Dict[str, float] = {}
        self._cooldown_periods: Dict[str, datetime] = {}
        
        # Seuils adaptatifs
        self._adaptive_thresholds: Dict[str, Dict[str, float]] = {}
        
    async def initialize(self):
        """Initialise la stratégie"""
        self.logger.info(f"Initializing {self.name} strategy...")
        
        try:
            # Calcule les baselines de volume pour chaque symbole
            await self._calculate_volume_baselines()
            
            # Initialise les seuils adaptatifs
            await self._initialize_adaptive_thresholds()
            
            self.initialized = True
            self.logger.info(f"Strategy {self.name} initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize strategy {self.name}: {e}")
            raise
            
    async def analyze(self, market_data: Union[Candle, Tick, Dict[str, Any]]) -> Optional[Signal]:
        """
        Analyse les données pour détecter les pumps
        
        Args:
            market_data: Données de marché (principalement des bougies 1m)
            
        Returns:
            Signal de BUY si pump détecté, None sinon
        """
        if not self.is_active():
            return None
            
        # Ne traite que les bougies fermées
        if not isinstance(market_data, Candle):
            return None
            
        symbol = market_data.symbol
        
        try:
            # Vérifie le cooldown
            if self._is_in_cooldown(symbol):
                return None
                
            # Collecte les données nécessaires
            analysis_data = await self._collect_analysis_data(symbol)
            if not analysis_data:
                return None
                
            # Détection multi-étapes
            pump_score = await self._calculate_pump_score(symbol, market_data, analysis_data)
            
            if pump_score >= 0.7:  # Seuil de détection
                return await self._create_pump_signal(symbol, market_data, analysis_data, pump_score)
                
            return None
            
        except Exception as e:
            self.logger.error(f"Error analyzing {symbol}: {e}")
            return None
            
    async def _collect_analysis_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Collecte toutes les données nécessaires à l'analyse"""
        try:
            data = {}
            
            # Récupère les bougies pour chaque timeframe
            for timeframe in self._required_timeframes:
                candles = self._get_candles(symbol, timeframe, 100)
                if len(candles) < 50:  # Minimum requis
                    self.logger.warning(f"Insufficient data for {symbol} {timeframe}")
                    return None
                    
                data[f"candles_{timeframe}"] = candles
                
            # Calcule les indicateurs de base
            current_candles_5m = data["candles_5m"]
            prices = [float(c.close_price) for c in current_candles_5m]
            volumes = [float(c.volume) for c in current_candles_5m]
            
            # RSI
            data["rsi"] = self._calculate_rsi(prices, 14)
            
            # Bollinger Bands
            data["bollinger"] = self._calculate_bollinger_bands(prices, 20, 2)
            
            # Volume stats
            data["volume_avg_20"] = np.mean(volumes[-20:]) if len(volumes) >= 20 else np.mean(volumes)
            data["volume_current"] = volumes[-1]
            data["volume_ratio"] = data["volume_current"] / data["volume_avg_20"] if data["volume_avg_20"] > 0 else 0
            
            # Price stats
            data["price_current"] = prices[-1]
            data["price_5min_ago"] = prices[-5] if len(prices) >= 5 else prices[0]
            data["price_change_5min"] = ((data["price_current"] - data["price_5min_ago"]) / data["price_5min_ago"]) * 100
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error collecting analysis data for {symbol}: {e}")
            return None
            
    async def _calculate_pump_score(
        self, 
        symbol: str, 
        current_candle: Candle, 
        analysis_data: Dict[str, Any]
    ) -> float:
        """
        Calcule un score de pump (0.0 à 1.0)
        Plus le score est élevé, plus la probabilité de pump est forte
        """
        score = 0.0
        reasons = []
        
        try:
            # 1. Analyse du volume (25% du score)
            volume_score = await self._analyze_volume_spike(symbol, analysis_data)
            score += volume_score * 0.25
            if volume_score > 0.5:
                reasons.append(f"Volume spike: {analysis_data['volume_ratio']:.1f}x")
                
            # 2. Analyse du prix (30% du score)
            price_score = await self._analyze_price_movement(symbol, analysis_data)
            score += price_score * 0.30
            if price_score > 0.5:
                reasons.append(f"Price surge: {analysis_data['price_change_5min']:.1f}%")
                
            # 3. Validation RSI (15% du score)
            rsi_score = await self._analyze_rsi_conditions(analysis_data)
            score += rsi_score * 0.15
            if rsi_score > 0.5:
                reasons.append(f"RSI favorable: {analysis_data['rsi']:.1f}")
                
            # 4. Bollinger Bands (15% du score)
            bb_score = await self._analyze_bollinger_breakout(analysis_data)
            score += bb_score * 0.15
            if bb_score > 0.5:
                reasons.append("Bollinger breakout")
                
            # 5. Confirmation multi-timeframe (15% du score)
            mtf_score = await self._analyze_multi_timeframe_confirmation(symbol, analysis_data)
            score += mtf_score * 0.15
            if mtf_score > 0.5:
                reasons.append("Multi-timeframe confirmation")
                
            # Log pour debug
            if score > 0.5:
                self.logger.info(
                    f"Pump analysis {symbol}: score={score:.3f}, reasons={reasons}"
                )
                
            return min(score, 1.0)
            
        except Exception as e:
            self.logger.error(f"Error calculating pump score for {symbol}: {e}")
            return 0.0
            
    async def _analyze_volume_spike(self, symbol: str, data: Dict[str, Any]) -> float:
        """Analyse le spike de volume"""
        try:
            volume_ratio = data["volume_ratio"]
            
            # Score basé sur le ratio de volume
            if volume_ratio >= self.volume_spike_threshold:
                # Score progressif : 3x = 0.5, 5x = 0.8, 10x = 1.0
                score = min(0.5 + (volume_ratio - 3) * 0.1, 1.0)
                return score
            elif volume_ratio >= 2.0:
                # Volume élevé mais pas exceptionnel
                return 0.3
            else:
                return 0.0
                
        except Exception as e:
            self.logger.error(f"Error analyzing volume spike: {e}")
            return 0.0
            
    async def _analyze_price_movement(self, symbol: str, data: Dict[str, Any]) -> float:
        """Analyse le mouvement de prix"""
        try:
            price_change = abs(data["price_change_5min"])
            
            # Score basé sur le changement de prix
            if price_change >= self.price_spike_threshold:
                # Score progressif : 5% = 0.5, 10% = 0.8, 20% = 1.0
                score = min(0.5 + (price_change - 5) * 0.02, 1.0)
                return score
            elif price_change >= 3.0:
                # Mouvement notable mais pas exceptionnel
                return 0.3
            else:
                return 0.0
                
        except Exception as e:
            self.logger.error(f"Error analyzing price movement: {e}")
            return 0.0
            
    async def _analyze_rsi_conditions(self, data: Dict[str, Any]) -> float:
        """Analyse les conditions RSI"""
        try:
            rsi = data.get("rsi")
            if rsi is None:
                return 0.0
                
            # On veut éviter les zones de surachat extrême
            if rsi > self.rsi_max_threshold:
                return 0.0  # Trop risqué
            elif rsi > 70:
                return 0.3  # Surachat mais acceptable
            elif 50 <= rsi <= 70:
                return 0.8  # Zone favorable
            elif 30 <= rsi < 50:
                return 1.0  # Zone très favorable (sortie de survente)
            else:
                return 0.5  # Zone survente, peut rebondir
                
        except Exception as e:
            self.logger.error(f"Error analyzing RSI conditions: {e}")
            return 0.0
            
    async def _analyze_bollinger_breakout(self, data: Dict[str, Any]) -> float:
        """Analyse la cassure des bandes de Bollinger"""
        try:
            bb = data.get("bollinger")
            if not bb:
                return 0.0
                
            current_price = data["price_current"]
            
            # Vérifie la cassure de la bande haute
            if current_price > bb["upper"]:
                # Distance par rapport à la bande
                distance_pct = ((current_price - bb["upper"]) / bb["upper"]) * 100
                
                if distance_pct > 2.0:
                    return 1.0  # Forte cassure
                elif distance_pct > 0.5:
                    return 0.8  # Cassure confirmée
                else:
                    return 0.5  # Cassure légère
            elif current_price > bb["middle"]:
                # Entre la moyenne et la bande haute
                return 0.3
            else:
                return 0.0
                
        except Exception as e:
            self.logger.error(f"Error analyzing Bollinger breakout: {e}")
            return 0.0
            
    async def _analyze_multi_timeframe_confirmation(self, symbol: str, data: Dict[str, Any]) -> float:
        """Analyse la confirmation sur plusieurs timeframes"""
        try:
            confirmations = 0
            total_timeframes = 0
            
            for timeframe in ["1m", "5m", "15m"]:
                candles_key = f"candles_{timeframe}"
                if candles_key not in data:
                    continue
                    
                candles = data[candles_key]
                if len(candles) < 10:
                    continue
                    
                total_timeframes += 1
                
                # Analyse la tendance récente
                recent_candles = candles[-5:]
                bullish_candles = sum(1 for c in recent_candles if c.close_price > c.open_price)
                
                # Analyse du volume récent
                recent_volumes = [float(c.volume) for c in recent_candles]
                avg_volume = np.mean([float(c.volume) for c in candles[-20:-5]] if len(candles) >= 25 else [float(c.volume) for c in candles[:-5]])
                
                volume_increasing = np.mean(recent_volumes) > avg_volume * 1.2
                
                # Confirmation si tendance haussière ET volume en hausse
                if bullish_candles >= 3 and volume_increasing:
                    confirmations += 1
                    
            if total_timeframes == 0:
                return 0.0
                
            confirmation_ratio = confirmations / total_timeframes
            return confirmation_ratio
            
        except Exception as e:
            self.logger.error(f"Error analyzing multi-timeframe confirmation: {e}")
            return 0.0
            
    async def _create_pump_signal(
        self, 
        symbol: str, 
        current_candle: Candle, 
        analysis_data: Dict[str, Any], 
        pump_score: float
    ) -> Signal:
        """Crée un signal d'achat pour un pump détecté"""
        try:
            # Calcule les prix d'entrée, stop-loss et take-profit
            current_price = current_candle.close_price
            
            # ATR pour calculer les stops dynamiques
            atr = self._calculate_atr(analysis_data["candles_5m"], 14)
            
            # Stop-loss basé sur ATR ou pourcentage fixe
            if atr:
                stop_loss = current_price - (Decimal(str(atr)) * Decimal(str(self.config.atr_multiplier or 2.0)))
            else:
                stop_loss = current_price * (1 - Decimal(str(self.config.stop_loss_percent / 100)))
                
            # Take-profit
            take_profit = current_price * (1 + Decimal(str(self.config.take_profit_percent / 100)))
            
            # Construction du signal
            signal = Signal(
                action="BUY",
                symbol=symbol,
                confidence=pump_score,
                reason=f"Pump detected (score: {pump_score:.3f})",
                timestamp=datetime.utcnow(),
                suggested_price=current_price,
                stop_loss=stop_loss,
                take_profit=take_profit,
                indicators={
                    "pump_score": pump_score,
                    "volume_ratio": analysis_data["volume_ratio"],
                    "price_change_5min": analysis_data["price_change_5min"],
                    "rsi": analysis_data.get("rsi"),
                    "bollinger_position": self._get_bollinger_position(analysis_data),
                    "atr": atr
                },
                entry_conditions=[
                    f"Volume spike: {analysis_data['volume_ratio']:.1f}x",
                    f"Price surge: {analysis_data['price_change_5min']:.1f}%",
                    f"RSI: {analysis_data.get('rsi', 'N/A')}",
                    "Multi-timeframe confirmation"
                ],
                risk_score=self._calculate_risk_score(analysis_data, pump_score)
            )
            
            # Enregistre dans l'historique
            self._record_signal(signal)
            
            # Active le cooldown
            self._set_cooldown(symbol)
            
            # Log du signal
            self._log_signal(signal)
            
            return signal
            
        except Exception as e:
            self.logger.error(f"Error creating pump signal for {symbol}: {e}")
            return None
            
    def _get_bollinger_position(self, analysis_data: Dict[str, Any]) -> str:
        """Détermine la position par rapport aux bandes de Bollinger"""
        bb = analysis_data.get("bollinger")
        if not bb:
            return "unknown"
            
        current_price = analysis_data["price_current"]
        
        if current_price > bb["upper"]:
            return "above_upper"
        elif current_price > bb["middle"]:
            return "upper_half"
        elif current_price > bb["lower"]:
            return "lower_half"
        else:
            return "below_lower"
            
    def _calculate_risk_score(self, analysis_data: Dict[str, Any], pump_score: float) -> float:
        """Calcule un score de risque (0.0 = faible risque, 1.0 = risque élevé)"""
        risk_factors = 0.0
        
        # RSI élevé = plus risqué
        rsi = analysis_data.get("rsi", 50)
        if rsi > 80:
            risk_factors += 0.4
        elif rsi > 70:
            risk_factors += 0.2
            
        # Volume très élevé peut indiquer un pump artificiel
        volume_ratio = analysis_data["volume_ratio"]
        if volume_ratio > 10:
            risk_factors += 0.3
        elif volume_ratio > 5:
            risk_factors += 0.1
            
        # Mouvement de prix extrême = plus risqué
        price_change = abs(analysis_data["price_change_5min"])
        if price_change > 20:
            risk_factors += 0.3
        elif price_change > 10:
            risk_factors += 0.1
            
        return min(risk_factors, 1.0)
        
    def _is_in_cooldown(self, symbol: str) -> bool:
        """Vérifie si un symbole est en période de cooldown"""
        if symbol not in self._cooldown_periods:
            return False
            
        cooldown_end = self._cooldown_periods[symbol]
        return datetime.utcnow() < cooldown_end
        
    def _set_cooldown(self, symbol: str):
        """Active le cooldown pour un symbole"""
        cooldown_duration = timedelta(minutes=self.config.cooldown_minutes)
        self._cooldown_periods[symbol] = datetime.utcnow() + cooldown_duration
        
    async def _calculate_volume_baselines(self):
        """Calcule les baselines de volume pour l'analyse adaptative"""
        # Cette méthode serait appelée périodiquement pour mettre à jour
        # les baselines de volume normaux pour chaque symbole
        pass
        
    async def _initialize_adaptive_thresholds(self):
        """Initialise les seuils adaptatifs basés sur l'historique"""
        # Cette méthode ajusterait les seuils selon les conditions de marché
        pass
        
    def on_config_updated(self, old_config: Any, new_config: Any):
        """Réagit aux changements de configuration"""
        self.volume_spike_threshold = new_config.volume_spike_threshold
        self.price_spike_threshold = new_config.price_spike_threshold
        self.time_window_minutes = new_config.time_window_minutes
        self.rsi_max_threshold = new_config.rsi_max_threshold
        
        self.logger.info(f"Configuration updated for {self.name}")
        
    def get_status(self) -> Dict[str, Any]:
        """Retourne le statut détaillé de la stratégie"""
        status = super().get_status()
        status.update({
            "pump_candidates": len(self._pump_candidates),
            "symbols_in_cooldown": len([s for s, end in self._cooldown_periods.items() 
                                      if datetime.utcnow() < end]),
            "volume_baselines_count": len(self._volume_baselines),
            "config": {
                "volume_spike_threshold": self.volume_spike_threshold,
                "price_spike_threshold": self.price_spike_threshold,
                "time_window_minutes": self.time_window_minutes,
                "rsi_max_threshold": self.rsi_max_threshold
            }
        })
        
        return status
