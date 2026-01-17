"""
Stratégie de scalping adaptatif avec ATR 5min
Trading haute fréquence avec analyse order book
"""

import asyncio
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from decimal import Decimal
import numpy as np
import pandas as pd

from strategies.base_strategy import BaseStrategy, Signal, InsufficientDataError
from strategies.technical_indicators import technical_indicators
from data_collection.data_structures import Candle, Tick, OrderBook, market_data_cache
from config.strategies_config import SCALPING_CONFIG


class ScalpingAdaptiveStrategy(BaseStrategy):
    """
    Stratégie de scalping adaptatif
    
    Caractéristiques:
    1. Timeframe principal: 5m avec confirmation 1m
    2. Stops dynamiques basés sur ATR
    3. Analyse de l'order book pour la liquidité
    4. Gestion stricte du risque et du temps
    5. Adaptation aux conditions de volatilité
    """
    
    def __init__(self, name: str, config: Any):
        super().__init__(name, config)
        
        # Configuration scalping
        self.main_timeframe = config.main_timeframe
        self.confirmation_timeframe = config.confirmation_timeframe
        self.atr_period = config.atr_period
        self.atr_stop_multiplier = config.atr_stop_multiplier
        self.atr_target_multiplier = config.atr_target_multiplier
        self.ema_fast = config.ema_fast
        self.ema_slow = config.ema_slow
        self.rsi_period = config.rsi_period
        self.min_price_movement_percent = config.min_price_movement_percent
        self.max_position_duration_minutes = config.max_position_duration_minutes
        self.max_daily_trades = config.max_daily_trades
        self.max_consecutive_losses = config.max_consecutive_losses
        self.daily_loss_limit_percent = config.daily_loss_limit_percent
        
        # Order book analysis
        self.analyze_order_book = config.analyze_order_book
        self.min_bid_ask_ratio = config.min_bid_ask_ratio
        
        # Timeframes requis
        self._required_timeframes = [self.main_timeframe, self.confirmation_timeframe]
        
        # État interne
        self._daily_trades: Dict[str, int] = {}
        self._consecutive_losses: Dict[str, int] = {}
        self._daily_pnl: Dict[str, float] = {}
        self._position_timers: Dict[str, datetime] = {}
        self._volatility_cache: Dict[str, float] = {}
        
        # Adaptateurs de volatilité
        self._volatility_regimes: Dict[str, str] = {}  # "low", "medium", "high"
        self._adaptive_params: Dict[str, Dict] = {}
        
    async def initialize(self):
        """Initialise la stratégie de scalping"""
        self.logger.info(f"Initializing {self.name} strategy...")
        
        try:
            # Initialise les métriques quotidiennes
            await self._reset_daily_metrics()
            
            # Calcule les régimes de volatilité initiaux
            await self._calculate_volatility_regimes()
            
            self.initialized = True
            self.logger.info(f"Strategy {self.name} initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize strategy {self.name}: {e}")
            raise
            
    async def analyze(self, market_data: Union[Candle, Tick, Dict[str, Any]]) -> Optional[Signal]:
        """
        Analyse pour scalping
        
        Args:
            market_data: Données de marché
            
        Returns:
            Signal de scalping ou None
        """
        if not self.is_active():
            return None
            
        symbol = market_data.symbol if hasattr(market_data, 'symbol') else None
        if not symbol:
            return None
            
        try:
            # Vérifie les limites quotidiennes
            if not await self._check_daily_limits(symbol):
                return None
                
            # Ne traite que les bougies fermées du timeframe principal
            if isinstance(market_data, Candle) and market_data.timeframe == self.main_timeframe:
                # Met à jour le régime de volatilité
                await self._update_volatility_regime(symbol)
                
                # Collecte les données d'analyse
                analysis_data = await self._collect_scalping_data(symbol)
                if not analysis_data:
                    return None
                    
                # Évalue les opportunités de scalping
                signal = await self._evaluate_scalping_opportunity(symbol, market_data, analysis_data)
                
                if signal:
                    self._record_signal(signal)
                    self._update_daily_trades(symbol)
                    self._log_signal(signal)
                    
                return signal
                
            return None
            
        except Exception as e:
            self.logger.error(f"Error analyzing scalping for {symbol}: {e}")
            return None
            
    async def _collect_scalping_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """Collecte les données pour l'analyse de scalping"""
        try:
            data = {}
            
            # Bougies principales (5m)
            candles_main = self._get_candles(symbol, self.main_timeframe, 50)
            if len(candles_main) < 30:
                return None
                
            # Bougies de confirmation (1m)
            candles_conf = self._get_candles(symbol, self.confirmation_timeframe, 100)
            if len(candles_conf) < 50:
                return None
                
            # Convertit en arrays
            arrays_main = technical_indicators.candles_to_arrays(candles_main)
            arrays_conf = technical_indicators.candles_to_arrays(candles_conf)
            
            # Indicateurs principaux (5m)
            data["ema_fast_main"] = technical_indicators.ema(arrays_main["close"], self.ema_fast)
            data["ema_slow_main"] = technical_indicators.ema(arrays_main["close"], self.ema_slow)
            data["rsi_main"] = technical_indicators.rsi(arrays_main["close"], self.rsi_period)
            data["atr_main"] = technical_indicators.atr(
                arrays_main["high"], arrays_main["low"], arrays_main["close"], self.atr_period
            )
            
            # Indicateurs de confirmation (1m)
            data["ema_fast_conf"] = technical_indicators.ema(arrays_conf["close"], self.ema_fast)
            data["ema_slow_conf"] = technical_indicators.ema(arrays_conf["close"], self.ema_slow)
            data["rsi_conf"] = technical_indicators.rsi(arrays_conf["close"], self.rsi_period)
            
            # Prix et volume actuels
            data["current_price"] = float(candles_main[-1].close_price)
            data["current_volume"] = float(candles_main[-1].volume)
            data["avg_volume"] = np.mean([float(c.volume) for c in candles_main[-10:]])
            
            # Volatilité et mouvement
            data["price_change_5m"] = self._calculate_price_change(candles_main, 1)
            data["price_change_15m"] = self._calculate_price_change(candles_main, 3)
            data["volatility"] = self._volatility_cache.get(symbol, 0.02)
            
            # Order book si activé
            if self.analyze_order_book:
                orderbook_data = await self._analyze_order_book(symbol)
                data.update(orderbook_data)
                
            # Régime de volatilité
            data["volatility_regime"] = self._volatility_regimes.get(symbol, "medium")
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error collecting scalping data for {symbol}: {e}")
            return None
            
    async def _evaluate_scalping_opportunity(
        self, 
        symbol: str, 
        current_candle: Candle, 
        data: Dict[str, Any]
    ) -> Optional[Signal]:
        """Évalue les opportunités de scalping"""
        
        current_price = data["current_price"]
        
        # 1. Vérifie les conditions de base
        if not await self._check_base_conditions(symbol, data):
            return None
            
        # 2. Détecte la direction du signal
        direction = await self._detect_scalping_direction(data)
        if direction == "HOLD":
            return None
            
        # 3. Valide avec les confirmations
        if not await self._validate_with_confirmations(direction, data):
            return None
            
        # 4. Vérifie l'order book
        if self.analyze_order_book and not await self._validate_order_book(direction, data):
            return None
            
        # 5. Crée le signal
        return await self._create_scalping_signal(symbol, direction, current_candle, data)
        
    async def _check_base_conditions(self, symbol: str, data: Dict[str, Any]) -> bool:
        """Vérifie les conditions de base pour le scalping"""
        try:
            # 1. Mouvement de prix minimum
            price_movement = abs(data["price_change_5m"])
            if price_movement < self.min_price_movement_percent:
                return False
                
            # 2. Volume suffisant
            volume_ratio = data["current_volume"] / data["avg_volume"]
            if volume_ratio < 0.8:
                return False
                
            # 3. Volatilité adaptée au scalping
            volatility = data["volatility"]
            if volatility < 0.005 or volatility > 0.05:  # Entre 0.5% et 5%
                return False
                
            # 4. ATR valide
            atr = data["atr_main"][-1] if len(data["atr_main"]) > 0 and not np.isnan(data["atr_main"][-1]) else None
            if not atr or atr <= 0:
                return False
                
            return True
            
        except Exception as e:
            self.logger.error(f"Error checking base conditions: {e}")
            return False
            
    async def _detect_scalping_direction(self, data: Dict[str, Any]) -> str:
        """Détecte la direction du signal de scalping"""
        try:
            signals = []
            
            # 1. Analyse EMA (timeframe principal)
            ema_fast = data["ema_fast_main"][-1] if len(data["ema_fast_main"]) > 0 else None
            ema_slow = data["ema_slow_main"][-1] if len(data["ema_slow_main"]) > 0 else None
            
            if ema_fast and ema_slow:
                if ema_fast > ema_slow:
                    signals.append("BUY")
                elif ema_fast < ema_slow:
                    signals.append("SELL")
                    
            # 2. Analyse RSI (zone favorable)
            rsi = data["rsi_main"][-1] if len(data["rsi_main"]) > 0 and not np.isnan(data["rsi_main"][-1]) else 50
            
            if 45 <= rsi <= 55:
                # Zone neutre, utilise le momentum
                if data["price_change_5m"] > 0:
                    signals.append("BUY")
                else:
                    signals.append("SELL")
            elif 30 <= rsi <= 45:
                signals.append("BUY")  # Potentiel rebond
            elif 55 <= rsi <= 70:
                signals.append("SELL")  # Potentiel retournement
                
            # 3. Momentum court terme
            price_change_15m = data["price_change_15m"]
            if abs(price_change_15m) > 0.5:  # Momentum significatif
                if price_change_15m > 0:
                    signals.append("BUY")
                else:
                    signals.append("SELL")
                    
            # 4. Décision finale
            buy_votes = signals.count("BUY")
            sell_votes = signals.count("SELL")
            
            if buy_votes > sell_votes and buy_votes >= 2:
                return "BUY"
            elif sell_votes > buy_votes and sell_votes >= 2:
                return "SELL"
            else:
                return "HOLD"
                
        except Exception as e:
            self.logger.error(f"Error detecting scalping direction: {e}")
            return "HOLD"
            
    async def _validate_with_confirmations(self, direction: str, data: Dict[str, Any]) -> bool:
        """Valide le signal avec le timeframe de confirmation"""
        try:
            # EMA confirmation sur 1m
            ema_fast_conf = data["ema_fast_conf"][-1] if len(data["ema_fast_conf"]) > 0 else None
            ema_slow_conf = data["ema_slow_conf"][-1] if len(data["ema_slow_conf"]) > 0 else None
            
            if not (ema_fast_conf and ema_slow_conf):
                return False
                
            # RSI confirmation
            rsi_conf = data["rsi_conf"][-1] if len(data["rsi_conf"]) > 0 and not np.isnan(data["rsi_conf"][-1]) else 50
            
            if direction == "BUY":
                # Confirmation haussière
                ema_confirm = ema_fast_conf >= ema_slow_conf
                rsi_confirm = rsi_conf < 80  # Pas en surachat extrême
                
                return ema_confirm and rsi_confirm
                
            elif direction == "SELL":
                # Confirmation baissière
                ema_confirm = ema_fast_conf <= ema_slow_conf
                rsi_confirm = rsi_conf > 20  # Pas en survente extrême
                
                return ema_confirm and rsi_confirm
                
            return False
            
        except Exception as e:
            self.logger.error(f"Error validating confirmations: {e}")
            return False
            
    async def _analyze_order_book(self, symbol: str) -> Dict[str, Any]:
        """Analyse l'order book pour la liquidité"""
        try:
            orderbook = market_data_cache.get_orderbook(symbol)
            if not orderbook:
                return {"orderbook_valid": False}
                
            # Analyse de base
            spread = orderbook.spread_percent
            if spread is None or spread > 0.5:  # Spread > 0.5%
                return {"orderbook_valid": False}
                
            # Ratio bid/ask volume
            bid_volume = sum(level.quantity for level in orderbook.bids[:5])
            ask_volume = sum(level.quantity for level in orderbook.asks[:5])
            
            if ask_volume == 0:
                bid_ask_ratio = 10.0
            else:
                bid_ask_ratio = float(bid_volume / ask_volume)
                
            # Profondeur du marché
            depth_5_levels = self._calculate_market_depth(orderbook, 5)
            
            return {
                "orderbook_valid": True,
                "spread_percent": spread,
                "bid_ask_ratio": bid_ask_ratio,
                "market_depth": depth_5_levels,
                "best_bid": float(orderbook.best_bid) if orderbook.best_bid else None,
                "best_ask": float(orderbook.best_ask) if orderbook.best_ask else None
            }
            
        except Exception as e:
            self.logger.error(f"Error analyzing order book: {e}")
            return {"orderbook_valid": False}
            
    async def _validate_order_book(self, direction: str, data: Dict[str, Any]) -> bool:
        """Valide les conditions de l'order book"""
        if not data.get("orderbook_valid", False):
            return False
            
        # Spread acceptable
        if data.get("spread_percent", 1.0) > 0.2:  # Max 0.2%
            return False
            
        # Ratio bid/ask selon la direction
        bid_ask_ratio = data.get("bid_ask_ratio", 1.0)
        
        if direction == "BUY" and bid_ask_ratio < self.min_bid_ask_ratio:
            return False
        elif direction == "SELL" and bid_ask_ratio > (1 / self.min_bid_ask_ratio):
            return False
            
        # Profondeur minimale
        if data.get("market_depth", 0) < 1000:  # Minimum 1000 USDT de liquidité
            return False
            
        return True
        
    def _calculate_market_depth(self, orderbook: OrderBook, levels: int) -> float:
        """Calcule la profondeur du marché"""
        try:
            bid_depth = sum(
                float(level.price * level.quantity) 
                for level in orderbook.bids[:levels]
            )
            
            ask_depth = sum(
                float(level.price * level.quantity)
                for level in orderbook.asks[:levels]
            )
            
            return min(bid_depth, ask_depth)
            
        except Exception:
            return 0.0
            
    async def _create_scalping_signal(
        self, 
        symbol: str, 
        direction: str, 
        current_candle: Candle, 
        data: Dict[str, Any]
    ) -> Signal:
        """Crée un signal de scalping"""
        
        current_price = Decimal(str(data["current_price"]))
        atr = data["atr_main"][-1] if len(data["atr_main"]) > 0 and not np.isnan(data["atr_main"][-1]) else data["current_price"] * 0.01
        
        # Adapte les paramètres selon le régime de volatilité
        volatility_regime = data["volatility_regime"]
        params = self._get_adaptive_params(volatility_regime)
        
        # Calcule les niveaux de prix
        if direction == "BUY":
            entry_price = current_price
            stop_loss = current_price - Decimal(str(atr * params["stop_multiplier"]))
            take_profit = current_price + Decimal(str(atr * params["target_multiplier"]))
            
        else:  # SELL
            entry_price = current_price
            stop_loss = current_price + Decimal(str(atr * params["stop_multiplier"]))
            take_profit = current_price - Decimal(str(atr * params["target_multiplier"]))
            
        # Calcule la confidence
        confidence = await self._calculate_scalping_confidence(data, direction)
        
        # Conditions d'entrée
        entry_conditions = []
        entry_conditions.append(f"EMA {self.ema_fast}/{self.ema_slow} alignment")
        entry_conditions.append(f"RSI: {data['rsi_main'][-1]:.1f}")
        entry_conditions.append(f"Volatility: {data['volatility']:.3f}")
        entry_conditions.append(f"Regime: {volatility_regime}")
        
        if data.get("orderbook_valid"):
            entry_conditions.append(f"Order book validated")
            
        return Signal(
            action=direction,
            symbol=symbol,
            confidence=confidence,
            reason=f"Scalping {direction.lower()} ({volatility_regime} volatility)",
            timestamp=datetime.utcnow(),
            suggested_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            indicators={
                "ema_fast": data["ema_fast_main"][-1] if len(data["ema_fast_main"]) > 0 else None,
                "ema_slow": data["ema_slow_main"][-1] if len(data["ema_slow_main"]) > 0 else None,
                "rsi": data["rsi_main"][-1] if len(data["rsi_main"]) > 0 else None,
                "atr": atr,
                "volatility": data["volatility"],
                "volatility_regime": volatility_regime,
                "price_change_5m": data["price_change_5m"],
                "volume_ratio": data["current_volume"] / data["avg_volume"],
                "spread_percent": data.get("spread_percent"),
                "market_depth": data.get("market_depth")
            },
            entry_conditions=entry_conditions,
            risk_score=self._calculate_risk_score(data, direction)
        )
        
    def _get_adaptive_params(self, volatility_regime: str) -> Dict[str, float]:
        """Récupère les paramètres adaptatifs selon la volatilité"""
        base_params = {
            "stop_multiplier": self.atr_stop_multiplier,
            "target_multiplier": self.atr_target_multiplier
        }
        
        if volatility_regime == "low":
            # Volatilité faible: stops plus serrés, targets plus proches
            return {
                "stop_multiplier": base_params["stop_multiplier"] * 0.8,
                "target_multiplier": base_params["target_multiplier"] * 0.8
            }
        elif volatility_regime == "high":
            # Volatilité élevée: stops plus larges, targets plus éloignés
            return {
                "stop_multiplier": base_params["stop_multiplier"] * 1.3,
                "target_multiplier": base_params["target_multiplier"] * 1.2
            }
        else:
            # Volatilité moyenne: paramètres standard
            return base_params
            
    async def _calculate_scalping_confidence(self, data: Dict[str, Any], direction: str) -> float:
        """Calcule la confidence du signal de scalping"""
        try:
            confidence = 0.5  # Base
            
            # 1. Alignement EMA (20%)
            ema_fast = data["ema_fast_main"][-1] if len(data["ema_fast_main"]) > 0 else None
            ema_slow = data["ema_slow_main"][-1] if len(data["ema_slow_main"]) > 0 else None
            
            if ema_fast and ema_slow:
                ema_diff = abs(ema_fast - ema_slow) / ema_slow
                if direction == "BUY" and ema_fast > ema_slow:
                    confidence += min(ema_diff * 10, 0.2)
                elif direction == "SELL" and ema_fast < ema_slow:
                    confidence += min(ema_diff * 10, 0.2)
                    
            # 2. RSI favorable (15%)
            rsi = data["rsi_main"][-1] if len(data["rsi_main"]) > 0 and not np.isnan(data["rsi_main"][-1]) else 50
            if 40 <= rsi <= 60:
                confidence += 0.15
            elif 35 <= rsi <= 65:
                confidence += 0.10
                
            # 3. Volume (15%)
            volume_ratio = data["current_volume"] / data["avg_volume"]
            if volume_ratio >= 1.2:
                confidence += min((volume_ratio - 1) * 0.3, 0.15)
                
            # 4. Volatilité appropriée (15%)
            volatility = data["volatility"]
            if 0.01 <= volatility <= 0.03:  # Volatilité idéale pour scalping
                confidence += 0.15
            elif 0.005 <= volatility <= 0.04:
                confidence += 0.10
                
            # 5. Order book (si disponible) (15%)
            if data.get("orderbook_valid"):
                spread = data.get("spread_percent", 0.5)
                if spread <= 0.1:
                    confidence += 0.15
                elif spread <= 0.2:
                    confidence += 0.10
                    
            # 6. Momentum (10%)
            price_change = abs(data["price_change_5m"])
            if price_change >= self.min_price_movement_percent:
                confidence += min(price_change * 0.02, 0.10)
                
            # 7. Confirmation timeframe (10%)
            # Simplifié: assume confirmation OK si on arrive ici
            confidence += 0.10
            
            return min(confidence, 0.95)
            
        except Exception as e:
            self.logger.error(f"Error calculating scalping confidence: {e}")
            return 0.5
            
    def _calculate_price_change(self, candles: List[Candle], periods: int) -> float:
        """Calcule le changement de prix sur N périodes"""
        if len(candles) < periods + 1:
            return 0.0
            
        old_price = float(candles[-(periods + 1)].close_price)
        new_price = float(candles[-1].close_price)
        
        return ((new_price - old_price) / old_price) * 100
        
    def _calculate_risk_score(self, data: Dict[str, Any], direction: str) -> float:
        """Calcule le score de risque pour le scalping"""
        risk = 0.0
        
        # 1. Volatilité extrême
        volatility = data["volatility"]
        if volatility > 0.04:
            risk += 0.3
        elif volatility < 0.005:
            risk += 0.2
            
        # 2. RSI extrême
        rsi = data["rsi_main"][-1] if len(data["rsi_main"]) > 0 and not np.isnan(data["rsi_main"][-1]) else 50
        if rsi > 75 or rsi < 25:
            risk += 0.2
            
        # 3. Spread large
        spread = data.get("spread_percent", 0)
        if spread > 0.3:
            risk += 0.2
            
        # 4. Volume faible
        volume_ratio = data["current_volume"] / data["avg_volume"]
        if volume_ratio < 0.7:
            risk += 0.1
            
        # 5. Scalping est intrinsèquement plus risqué
        risk += 0.1
        
        return min(risk, 1.0)
        
    async def _check_daily_limits(self, symbol: str) -> bool:
        """Vérifie les limites quotidiennes"""
        today = datetime.utcnow().date()
        
        # Vérifie le nombre de trades
        daily_trades = self._daily_trades.get(f"{symbol}_{today}", 0)
        if daily_trades >= self.max_daily_trades:
            return False
            
        # Vérifie les pertes consécutives
        consecutive_losses = self._consecutive_losses.get(symbol, 0)
        if consecutive_losses >= self.max_consecutive_losses:
            return False
            
        # Vérifie la perte quotidienne
        daily_pnl = self._daily_pnl.get(f"{symbol}_{today}", 0.0)
        if daily_pnl <= -self.daily_loss_limit_percent:
            return False
            
        return True
        
    def _update_daily_trades(self, symbol: str):
        """Met à jour le compteur de trades quotidiens"""
        today = datetime.utcnow().date()
        key = f"{symbol}_{today}"
        self._daily_trades[key] = self._daily_trades.get(key, 0) + 1
        
    async def _reset_daily_metrics(self):
        """Remet à zéro les métriques quotidiennes"""
        today = datetime.utcnow().date()
        
        # Nettoie les anciennes données
        keys_to_remove = []
        for key in self._daily_trades.keys():
            if not key.endswith(str(today)):
                keys_to_remove.append(key)
                
        for key in keys_to_remove:
            del self._daily_trades[key]
            
        # Même chose pour PnL
        keys_to_remove = []
        for key in self._daily_pnl.keys():
            if not key.endswith(str(today)):
                keys_to_remove.append(key)
                
        for key in keys_to_remove:
            del self._daily_pnl[key]
            
    async def _calculate_volatility_regimes(self):
        """Calcule les régimes de volatilité pour chaque symbole"""
        # Cette méthode serait appelée périodiquement
        # pour classifier la volatilité en "low", "medium", "high"
        pass
        
    async def _update_volatility_regime(self, symbol: str):
        """Met à jour le régime de volatilité d'un symbole"""
        try:
            candles = self._get_candles(symbol, self.main_timeframe, 20)
            if len(candles) < 10:
                return
                
            # Calcule la volatilité récente (écart-type des returns)
            prices = [float(c.close_price) for c in candles]
            returns = [
                (prices[i] - prices[i-1]) / prices[i-1] 
                for i in range(1, len(prices))
            ]
            
            volatility = np.std(returns) if returns else 0.02
            self._volatility_cache[symbol] = volatility
            
            # Classification du régime
            if volatility < 0.01:
                regime = "low"
            elif volatility > 0.03:
                regime = "high"
            else:
                regime = "medium"
                
            self._volatility_regimes[symbol] = regime
            
        except Exception as e:
            self.logger.error(f"Error updating volatility regime for {symbol}: {e}")
            
    def get_status(self) -> Dict[str, Any]:
        """Retourne le statut détaillé de la stratégie"""
        status = super().get_status()
        
        today = datetime.utcnow().date()
        total_daily_trades = sum(
            count for key, count in self._daily_trades.items()
            if key.endswith(str(today))
        )
        
        status.update({
            "daily_trades_today": total_daily_trades,
            "max_daily_trades": self.max_daily_trades,
            "symbols_in_consecutive_losses": len([
                k for k, v in self._consecutive_losses.items() if v > 0
            ]),
            "volatility_regimes": self._volatility_regimes.copy(),
            "config": {
                "main_timeframe": self.main_timeframe,
                "confirmation_timeframe": self.confirmation_timeframe,
                "atr_period": self.atr_period,
                "max_daily_trades": self.max_daily_trades,
                "max_consecutive_losses": self.max_consecutive_losses,
                "analyze_order_book": self.analyze_order_book
            }
        })
        
        return status
