"""
Gestionnaire de risques avancé
Filtres anti-faux signaux, gestion position sizing et arrêts d'urgence
"""

import asyncio
import threading
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from dataclasses import dataclass
from enum import Enum
import numpy as np

from core.message_bus import message_bus
from core.event_types import (
    EventType, BuySignalEvent, SellSignalEvent, OrderRequestEvent,
    RiskLimitExceededEvent, StopLossTriggeredEvent, EmergencyStopEvent,
    Priority
)
from config.risk_config import RISK_CONFIG, STOP_LOSS_CONFIG, POSITION_SIZING_CONFIG, RISK_LIMITS_CONFIG
from data_collection.data_structures import market_data_cache
from utils.logger import get_logger


class RiskDecision(Enum):
    """Décisions du gestionnaire de risques"""
    APPROVED = "approved"
    REJECTED = "rejected"
    MODIFIED = "modified"
    EMERGENCY_STOP = "emergency_stop"


@dataclass
class RiskAssessment:
    """Évaluation des risques"""
    decision: RiskDecision
    reason: str
    risk_score: float  # 0.0 à 1.0
    suggested_modifications: Dict[str, Any] = None
    max_position_size: Optional[Decimal] = None
    recommended_stop_loss: Optional[Decimal] = None
    recommended_take_profit: Optional[Decimal] = None
    
    def __post_init__(self):
        if self.suggested_modifications is None:
            self.suggested_modifications = {}


@dataclass
class PositionRisk:
    """Risque d'une position"""
    symbol: str
    size_percent: float
    current_pnl_percent: float
    duration_hours: float
    stop_loss_distance_percent: float
    correlation_with_portfolio: float
    max_potential_loss_percent: float


class RiskManager:
    """
    Gestionnaire de risques principal
    
    Fonctionnalités:
    1. Validation des signaux et ordres
    2. Calcul de position sizing dynamique
    3. Gestion des stop-loss adaptatifs
    4. Monitoring des limites de risque
    5. Arrêt d'urgence automatique
    6. Filtrage anti-faux signaux
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        
        # Configuration
        self._config = RISK_CONFIG
        self._stop_loss_config = STOP_LOSS_CONFIG
        self._position_sizing_config = POSITION_SIZING_CONFIG
        self._limits_config = RISK_LIMITS_CONFIG
        
        # État
        self._running = False
        self._emergency_stop_active = False
        
        # Positions et expositions
        self._positions: Dict[str, Dict[str, Any]] = {}
        self._total_exposure = Decimal("0")
        self._sector_exposures: Dict[str, Decimal] = {}
        
        # Métriques de risque
        self._daily_pnl = Decimal("0")
        self._max_drawdown = Decimal("0")
        self._current_drawdown = Decimal("0")
        self._peak_capital = Decimal("0")
        
        # Historique des décisions
        self._risk_decisions: List[RiskAssessment] = []
        self._max_history_size = 10000
        
        # Statistiques
        self._stats = {
            "total_signals_evaluated": 0,
            "signals_approved": 0,
            "signals_rejected": 0,
            "signals_modified": 0,
            "emergency_stops_triggered": 0,
            "avg_risk_score": 0.0
        }
        
        # Message bus
        self._message_bus = message_bus
        self._subscription_ids: List[str] = []
        
        # Locks pour thread safety
        self._positions_lock = threading.RLock()
        self._stats_lock = threading.RLock()
        
        # Capital initial
        self._initial_capital = Decimal("1000.0")  # À configurer
        self._current_capital = self._initial_capital
        
    async def start(self):
        """Démarre le gestionnaire de risques"""
        if self._running:
            self.logger.warning("Risk manager already running")
            return
            
        self.logger.info("Starting risk manager...")
        
        try:
            # S'abonne aux événements critiques
            await self._subscribe_to_events()
            
            # Initialise les métriques
            await self._initialize_metrics()
            
            # Démarre le monitoring périodique
            await self._start_monitoring()
            
            self._running = True
            self.logger.info("Risk manager started successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to start risk manager: {e}")
            raise
            
    async def stop(self):
        """Arrête le gestionnaire de risques"""
        if not self._running:
            return
            
        self.logger.info("Stopping risk manager...")
        
        # Désabonne des événements
        for sub_id in self._subscription_ids:
            self._message_bus.unsubscribe(sub_id)
            
        self._running = False
        self.logger.info("Risk manager stopped")
        
    async def _subscribe_to_events(self):
        """S'abonne aux événements critiques"""
        # Signaux de trading
        signal_sub = self._message_bus.subscribe(
            self._handle_trading_signal,
            [EventType.SIGNAL_BUY, EventType.SIGNAL_SELL],
            subscriber_name="risk_manager"
        )
        self._subscription_ids.append(signal_sub)
        
        # Ordres (pour validation finale)
        order_sub = self._message_bus.subscribe(
            self._handle_order_request,
            [EventType.ORDER_REQUEST],
            subscriber_name="risk_manager"
        )
        self._subscription_ids.append(order_sub)
        
    async def _handle_trading_signal(self, event):
        """Gère les signaux de trading entrants"""
        try:
            if self._emergency_stop_active:
                self.logger.warning("Emergency stop active, rejecting all signals")
                return
                
            # Évalue le risque du signal
            assessment = await self.evaluate_signal_risk(event)
            
            # Enregistre la décision
            self._record_risk_decision(assessment)
            
            # Action selon la décision
            if assessment.decision == RiskDecision.APPROVED:
                await self._approve_signal(event, assessment)
            elif assessment.decision == RiskDecision.MODIFIED:
                await self._modify_and_approve_signal(event, assessment)
            elif assessment.decision == RiskDecision.REJECTED:
                await self._reject_signal(event, assessment)
            elif assessment.decision == RiskDecision.EMERGENCY_STOP:
                await self._trigger_emergency_stop(assessment.reason)
                
        except Exception as e:
            self.logger.error(f"Error handling trading signal: {e}")
            
    async def _handle_order_request(self, event):
        """Validation finale des ordres"""
        try:
            if self._emergency_stop_active:
                self.logger.warning("Emergency stop active, blocking order")
                # Publier un événement de rejet d'ordre
                return
                
            # Validation finale avant exécution
            validation_result = await self._validate_order_execution(event)
            
            if not validation_result["valid"]:
                self.logger.warning(f"Order validation failed: {validation_result['reason']}")
                # Publier événement de rejet
                
        except Exception as e:
            self.logger.error(f"Error validating order: {e}")
            
    async def evaluate_signal_risk(self, signal_event) -> RiskAssessment:
        """
        Évalue le risque d'un signal de trading
        
        Args:
            signal_event: Événement de signal (BuySignalEvent ou SellSignalEvent)
            
        Returns:
            RiskAssessment: Évaluation complète du risque
        """
        try:
            with self._stats_lock:
                self._stats["total_signals_evaluated"] += 1
                
            symbol = signal_event.symbol
            suggested_price = signal_event.suggested_price
            stop_loss = getattr(signal_event, 'stop_loss', None)
            take_profit = getattr(signal_event, 'take_profit', None)
            
            # 1. Vérifications de base
            basic_checks = await self._perform_basic_checks(signal_event)
            if not basic_checks["passed"]:
                return RiskAssessment(
                    decision=RiskDecision.REJECTED,
                    reason=basic_checks["reason"],
                    risk_score=1.0
                )
                
            # 2. Calcul du score de risque
            risk_score = await self._calculate_comprehensive_risk_score(signal_event)
            
            # 3. Vérification des limites
            limits_check = await self._check_risk_limits(signal_event, risk_score)
            if not limits_check["passed"]:
                if limits_check.get("emergency", False):
                    return RiskAssessment(
                        decision=RiskDecision.EMERGENCY_STOP,
                        reason=limits_check["reason"],
                        risk_score=risk_score
                    )
                else:
                    return RiskAssessment(
                        decision=RiskDecision.REJECTED,
                        reason=limits_check["reason"],
                        risk_score=risk_score
                    )
                    
            # 4. Calcul de la taille de position
            position_size = await self._calculate_position_size(signal_event, risk_score)
            
            # 5. Optimisation des stops
            optimized_stops = await self._optimize_stop_levels(signal_event, position_size)
            
            # 6. Décision finale
            if risk_score > 0.8:
                return RiskAssessment(
                    decision=RiskDecision.REJECTED,
                    reason=f"Risk score too high: {risk_score:.3f}",
                    risk_score=risk_score
                )
            elif risk_score > 0.6 or optimized_stops["modified"]:
                return RiskAssessment(
                    decision=RiskDecision.MODIFIED,
                    reason=f"Signal modified for risk management (score: {risk_score:.3f})",
                    risk_score=risk_score,
                    max_position_size=position_size,
                    recommended_stop_loss=optimized_stops["stop_loss"],
                    recommended_take_profit=optimized_stops["take_profit"],
                    suggested_modifications={
                        "position_size": float(position_size),
                        "stop_loss": float(optimized_stops["stop_loss"]) if optimized_stops["stop_loss"] else None,
                        "take_profit": float(optimized_stops["take_profit"]) if optimized_stops["take_profit"] else None,
                        "risk_adjusted": True
                    }
                )
            else:
                return RiskAssessment(
                    decision=RiskDecision.APPROVED,
                    reason=f"Signal approved (risk score: {risk_score:.3f})",
                    risk_score=risk_score,
                    max_position_size=position_size
                )
                
        except Exception as e:
            self.logger.error(f"Error evaluating signal risk: {e}")
            return RiskAssessment(
                decision=RiskDecision.REJECTED,
                reason=f"Risk evaluation error: {str(e)}",
                risk_score=1.0
            )
            
    async def _perform_basic_checks(self, signal_event) -> Dict[str, Any]:
        """Vérifications de base du signal"""
        try:
            symbol = signal_event.symbol
            
            # 1. Vérification du marché
            latest_candle = market_data_cache.get_latest_candle(symbol, "5m")
            if not latest_candle:
                return {"passed": False, "reason": "No market data available"}
                
            # 2. Vérification de la liquidité
            orderbook = market_data_cache.get_orderbook(symbol)
            if orderbook and orderbook.spread_percent:
                if orderbook.spread_percent > self._limits_config.max_spread_percent:
                    return {"passed": False, "reason": f"Spread too wide: {orderbook.spread_percent:.3f}%"}
                    
            # 3. Vérification du volume
            if latest_candle.volume < Decimal(str(self._limits_config.min_daily_volume_usdt)):
                return {"passed": False, "reason": "Insufficient volume"}
                
            # 4. Vérification de la corrélation
            correlation_check = await self._check_correlation_limits(symbol)
            if not correlation_check["passed"]:
                return correlation_check
                
            return {"passed": True}
            
        except Exception as e:
            return {"passed": False, "reason": f"Basic checks error: {str(e)}"}
            
    async def _calculate_comprehensive_risk_score(self, signal_event) -> float:
        """Calcule un score de risque complet"""
        try:
            risk_factors = []
            
            symbol = signal_event.symbol
            confidence = getattr(signal_event, 'confidence', 0.5)
            
            # 1. Score de base inversé de la confidence
            base_risk = 1.0 - confidence
            risk_factors.append(("base_confidence", base_risk, 0.2))
            
            # 2. Risque de volatilité
            volatility_risk = await self._assess_volatility_risk(symbol)
            risk_factors.append(("volatility", volatility_risk, 0.15))
            
            # 3. Risque de liquidité
            liquidity_risk = await self._assess_liquidity_risk(symbol)
            risk_factors.append(("liquidity", liquidity_risk, 0.15))
            
            # 4. Risque de corrélation
            correlation_risk = await self._assess_correlation_risk(symbol)
            risk_factors.append(("correlation", correlation_risk, 0.1))
            
            # 5. Risque temporel (heure de la journée, jour de la semaine)
            temporal_risk = await self._assess_temporal_risk()
            risk_factors.append(("temporal", temporal_risk, 0.1))
            
            # 6. Risque de concentration
            concentration_risk = await self._assess_concentration_risk(symbol)
            risk_factors.append(("concentration", concentration_risk, 0.15))
            
            # 7. Risque de drawdown actuel
            drawdown_risk = await self._assess_drawdown_risk()
            risk_factors.append(("drawdown", drawdown_risk, 0.15))
            
            # Calcul pondéré
            total_risk = sum(risk * weight for _, risk, weight in risk_factors)
            
            # Limitation entre 0 et 1
            return max(0.0, min(1.0, total_risk))
            
        except Exception as e:
            self.logger.error(f"Error calculating risk score: {e}")
            return 0.8  # Score élevé en cas d'erreur
            
    async def _assess_volatility_risk(self, symbol: str) -> float:
        """Évalue le risque de volatilité"""
        try:
            candles = market_data_cache.get_candles(symbol, "5m", 20)
            if len(candles) < 10:
                return 0.5
                
            # Calcule la volatilité récente
            prices = [float(c.close_price) for c in candles]
            returns = [(prices[i] - prices[i-1]) / prices[i-1] for i in range(1, len(prices))]
            volatility = np.std(returns) if returns else 0.02
            
            # Score basé sur la volatilité
            if volatility > 0.05:  # >5% volatilité = très risqué
                return 0.9
            elif volatility > 0.03:  # >3% = risqué
                return 0.7
            elif volatility > 0.015:  # >1.5% = modéré
                return 0.4
            elif volatility < 0.005:  # <0.5% = faible volatilité = aussi risqué
                return 0.6
            else:
                return 0.2  # Volatilité normale
                
        except Exception as e:
            self.logger.error(f"Error assessing volatility risk: {e}")
            return 0.5
            
    async def _assess_liquidity_risk(self, symbol: str) -> float:
        """Évalue le risque de liquidité"""
        try:
            orderbook = market_data_cache.get_orderbook(symbol)
            if not orderbook:
                return 0.8  # Pas d'order book = risqué
                
            # Spread
            spread_risk = 0.0
            if orderbook.spread_percent:
                if orderbook.spread_percent > 0.5:
                    spread_risk = 0.8
                elif orderbook.spread_percent > 0.2:
                    spread_risk = 0.5
                elif orderbook.spread_percent > 0.1:
                    spread_risk = 0.2
                    
            # Profondeur
            depth_risk = 0.0
            if len(orderbook.bids) < 5 or len(orderbook.asks) < 5:
                depth_risk = 0.6
            elif len(orderbook.bids) < 10 or len(orderbook.asks) < 10:
                depth_risk = 0.3
                
            return max(spread_risk, depth_risk)
            
        except Exception as e:
            self.logger.error(f"Error assessing liquidity risk: {e}")
            return 0.5
            
    async def _assess_correlation_risk(self, symbol: str) -> float:
        """Évalue le risque de corrélation avec le portefeuille"""
        try:
            # Simplifié: vérifie si on a déjà des positions corrélées
            with self._positions_lock:
                if not self._positions:
                    return 0.0
                    
                # Vérifie si c'est le même symbole
                if symbol in self._positions:
                    return 0.7  # Déjà une position sur ce symbole
                    
                # Vérifie les corrélations par secteur (simplifié)
                # Par exemple, toutes les cryptos sont corrélées à BTC
                base_asset = symbol.split('/')[0]
                similar_positions = [
                    pos for pos_symbol, pos in self._positions.items()
                    if pos_symbol.startswith(base_asset) or base_asset in pos_symbol
                ]
                
                if len(similar_positions) > 2:
                    return 0.6  # Trop de positions similaires
                elif len(similar_positions) > 0:
                    return 0.3
                else:
                    return 0.1
                    
        except Exception as e:
            self.logger.error(f"Error assessing correlation risk: {e}")
            return 0.3
            
    async def _assess_temporal_risk(self) -> float:
        """Évalue le risque temporel"""
        try:
            now = datetime.utcnow()
            hour = now.hour
            weekday = now.weekday()
            
            risk = 0.0
            
            # Heures de faible liquidité (nuit UTC)
            if 0 <= hour <= 6 or 22 <= hour <= 23:
                risk += 0.2
                
            # Weekend (crypto trade 24/7 mais moins de volume)
            if weekday >= 5:  # Samedi/Dimanche
                risk += 0.1
                
            return risk
            
        except Exception:
            return 0.1
            
    async def _assess_concentration_risk(self, symbol: str) -> float:
        """Évalue le risque de concentration"""
        try:
            with self._positions_lock:
                if not self._positions:
                    return 0.0
                    
                # Vérifie l'exposition totale
                if self._total_exposure > Decimal(str(self._limits_config.max_total_exposure_percent)):
                    return 0.8
                    
                # Vérifie le nombre de positions
                if len(self._positions) >= self._limits_config.max_positions_count:
                    return 0.7
                    
                return 0.1
                
        except Exception as e:
            self.logger.error(f"Error assessing concentration risk: {e}")
            return 0.3
            
    async def _assess_drawdown_risk(self) -> float:
        """Évalue le risque basé sur le drawdown actuel"""
        try:
            current_dd_pct = float(self._current_drawdown)
            
            if current_dd_pct > 15.0:  # >15% drawdown
                return 0.9
            elif current_dd_pct > 10.0:  # >10% drawdown
                return 0.7
            elif current_dd_pct > 5.0:  # >5% drawdown
                return 0.4
            else:
                return 0.1
                
        except Exception:
            return 0.2
            
    async def _check_risk_limits(self, signal_event, risk_score: float) -> Dict[str, Any]:
        """Vérifie les limites de risque"""
        try:
            # 1. Limite de drawdown
            if self._current_drawdown > Decimal(str(self._limits_config.max_drawdown_percent * 100)):
                return {
                    "passed": False,
                    "reason": f"Maximum drawdown exceeded: {self._current_drawdown}%",
                    "emergency": True
                }
                
            # 2. Limite de perte quotidienne
            daily_loss_pct = abs(float(self._daily_pnl)) if self._daily_pnl < 0 else 0
            if daily_loss_pct > self._limits_config.max_daily_loss_percent * 100:
                return {
                    "passed": False,
                    "reason": f"Daily loss limit exceeded: {daily_loss_pct:.2f}%"
                }
                
            # 3. Limite d'exposition totale
            if self._total_exposure > Decimal(str(self._limits_config.max_total_exposure_percent)):
                return {
                    "passed": False,
                    "reason": f"Total exposure limit exceeded: {self._total_exposure:.2f}%"
                }
                
            # 4. Score de risque trop élevé
            if risk_score > 0.85:
                return {
                    "passed": False,
                    "reason": f"Risk score too high: {risk_score:.3f}"
                }
                
            return {"passed": True}
            
        except Exception as e:
            self.logger.error(f"Error checking risk limits: {e}")
            return {"passed": False, "reason": f"Risk limits check error: {str(e)}"}
            
    async def _calculate_position_size(self, signal_event, risk_score: float) -> Decimal:
        """Calcule la taille de position optimale"""
        try:
            base_size_pct = self._position_sizing_config.base_position_percent
            
            # Ajustement selon le score de risque
            risk_adjustment = 1.0 - (risk_score * 0.5)  # Réduit de 50% max
            
            # Ajustement selon la volatilité
            symbol = signal_event.symbol
            volatility_adj = await self._get_volatility_adjustment(symbol)
            
            # Ajustement selon la confidence
            confidence = getattr(signal_event, 'confidence', 0.5)
            confidence_adj = 0.5 + (confidence * 0.5)  # Entre 0.5 et 1.0
            
            # Calcul final
            adjusted_size_pct = base_size_pct * risk_adjustment * volatility_adj * confidence_adj
            
            # Limites
            min_size = self._position_sizing_config.min_position_percent
            max_size = self._position_sizing_config.max_position_percent
            
            final_size_pct = max(min_size, min(max_size, adjusted_size_pct))
            
            # Convertit en capital
            position_size = self._current_capital * Decimal(str(final_size_pct))
            
            return position_size.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
            
        except Exception as e:
            self.logger.error(f"Error calculating position size: {e}")
            return self._current_capital * Decimal(str(self._position_sizing_config.min_position_percent))
            
    async def _get_volatility_adjustment(self, symbol: str) -> float:
        """Calcule l'ajustement basé sur la volatilité"""
        try:
            candles = market_data_cache.get_candles(symbol, "5m", 20)
            if len(candles) < 10:
                return 1.0
                
            prices = [float(c.close_price) for c in candles]
            returns = [(prices[i] - prices[i-1]) / prices[i-1] for i in range(1, len(prices))]
            volatility = np.std(returns) if returns else 0.02
            
            # Plus la volatilité est élevée, plus on réduit la taille
            if volatility > 0.04:
                return 0.5  # Réduction de 50%
            elif volatility > 0.02:
                return 0.7  # Réduction de 30%
            elif volatility < 0.005:
                return 1.2  # Augmentation de 20% si volatilité très faible
            else:
                return 1.0
                
        except Exception:
            return 1.0
            
    async def _optimize_stop_levels(self, signal_event, position_size: Decimal) -> Dict[str, Any]:
        """Optimise les niveaux de stop-loss et take-profit"""
        try:
            symbol = signal_event.symbol
            current_price = signal_event.suggested_price or Decimal("0")
            original_stop = getattr(signal_event, 'stop_loss', None)
            original_tp = getattr(signal_event, 'take_profit', None)
            
            modified = False
            
            # Calcule ATR pour stops dynamiques
            candles = market_data_cache.get_candles(symbol, "5m", 20)
            atr = None
            if len(candles) >= 14:
                from strategies.technical_indicators import technical_indicators
                arrays = technical_indicators.candles_to_arrays(candles)
                atr_values = technical_indicators.atr(arrays["high"], arrays["low"], arrays["close"], 14)
                if len(atr_values) > 0 and not np.isnan(atr_values[-1]):
                    atr = atr_values[-1]
                    
            # Stop-loss optimisé
            optimized_stop = original_stop
            if self._stop_loss_config.use_atr_based and atr:
                atr_stop_distance = Decimal(str(atr * self._stop_loss_config.atr_multiplier))
                
                if isinstance(signal_event, BuySignalEvent):
                    atr_stop = current_price - atr_stop_distance
                else:  # SELL
                    atr_stop = current_price + atr_stop_distance
                    
                # Utilise le stop le plus restrictif
                if original_stop:
                    if isinstance(signal_event, BuySignalEvent):
                        optimized_stop = max(original_stop, atr_stop)
                    else:
                        optimized_stop = min(original_stop, atr_stop)
                    modified = optimized_stop != original_stop
                else:
                    optimized_stop = atr_stop
                    modified = True
                    
            # Take-profit optimisé (ratio risk/reward)
            optimized_tp = original_tp
            if optimized_stop and current_price:
                stop_distance = abs(current_price - optimized_stop)
                min_reward_ratio = Decimal("1.5")  # Risk/Reward minimum 1:1.5
                
                if isinstance(signal_event, BuySignalEvent):
                    min_tp = current_price + (stop_distance * min_reward_ratio)
                    if not original_tp or original_tp < min_tp:
                        optimized_tp = min_tp
                        modified = True
                else:  # SELL
                    min_tp = current_price - (stop_distance * min_reward_ratio)
                    if not original_tp or original_tp > min_tp:
                        optimized_tp = min_tp
                        modified = True
                        
            return {
                "stop_loss": optimized_stop,
                "take_profit": optimized_tp,
                "modified": modified
            }
            
        except Exception as e:
            self.logger.error(f"Error optimizing stop levels: {e}")
            return {
                "stop_loss": getattr(signal_event, 'stop_loss', None),
                "take_profit": getattr(signal_event, 'take_profit', None),
                "modified": False
            }
            
    async def _check_correlation_limits(self, symbol: str) -> Dict[str, Any]:
        """Vérifie les limites de corrélation"""
        try:
            with self._positions_lock:
                # Vérifie si on dépasse la limite de concentration sur un actif
                base_asset = symbol.split('/')[0]
                
                related_positions = [
                    pos for pos_symbol, pos in self._positions.items()
                    if base_asset in pos_symbol
                ]
                
                if len(related_positions) >= 3:  # Max 3 positions sur le même actif de base
                    return {
                        "passed": False,
                        "reason": f"Too many positions on {base_asset}"
                    }
                    
                return {"passed": True}
                
        except Exception as e:
            self.logger.error(f"Error checking correlation limits: {e}")
            return {"passed": True}  # En cas d'erreur, on laisse passer
            
    async def _validate_order_execution(self, order_event) -> Dict[str, Any]:
        """Validation finale avant exécution d'ordre"""
        try:
            symbol = order_event.symbol
            quantity = order_event.quantity
            price = getattr(order_event, 'price', None)
            
            # 1. Vérification de la taille minimale
            min_order_size = Decimal("10.0")  # À configurer par exchange
            if quantity * (price or Decimal("1")) < min_order_size:
                return {
                    "valid": False,
                    "reason": f"Order size too small: {quantity * (price or Decimal('1'))}"
                }
                
            # 2. Vérification de la liquidité instantanée
            orderbook = market_data_cache.get_orderbook(symbol)
            if orderbook and price:
                side = order_event.side.lower()
                if side == "buy" and orderbook.best_ask:
                    if price > orderbook.best_ask * Decimal("1.01"):  # Prix trop élevé
                        return {
                            "valid": False,
                            "reason": "Order price too far from market"
                        }
                elif side == "sell" and orderbook.best_bid:
                    if price < orderbook.best_bid * Decimal("0.99"):  # Prix trop bas
                        return {
                            "valid": False,
                            "reason": "Order price too far from market"
                        }
                        
            return {"valid": True}
            
        except Exception as e:
            self.logger.error(f"Error validating order execution: {e}")
            return {"valid": False, "reason": f"Validation error: {str(e)}"}
            
    async def _approve_signal(self, signal_event, assessment: RiskAssessment):
        """Approuve un signal"""
        with self._stats_lock:
            self._stats["signals_approved"] += 1
            
        self.logger.info(f"Signal APPROVED: {signal_event.symbol} {signal_event.action}")
        
    async def _modify_and_approve_signal(self, signal_event, assessment: RiskAssessment):
        """Modifie et approuve un signal"""
        with self._stats_lock:
            self._stats["signals_modified"] += 1
            
        self.logger.info(
            f"Signal MODIFIED: {signal_event.symbol} {signal_event.action} "
            f"(modifications: {assessment.suggested_modifications})"
        )
        
    async def _reject_signal(self, signal_event, assessment: RiskAssessment):
        """Rejette un signal"""
        with self._stats_lock:
            self._stats["signals_rejected"] += 1
            
        self.logger.warning(
            f"Signal REJECTED: {signal_event.symbol} {signal_event.action} "
            f"(reason: {assessment.reason})"
        )
        
    async def _trigger_emergency_stop(self, reason: str):
        """Déclenche l'arrêt d'urgence"""
        if self._emergency_stop_active:
            return
            
        self._emergency_stop_active = True
        
        with self._stats_lock:
            self._stats["emergency_stops_triggered"] += 1
            
        self.logger.critical(f"EMERGENCY STOP TRIGGERED: {reason}")
        
        # Publie l'événement d'arrêt d'urgence
        emergency_event = EmergencyStopEvent(
            source="risk_manager",
            trigger_reason=reason,
            severity=Priority.CRITICAL,
            message=f"Emergency stop activated: {reason}",
            action_required=True,
            positions_to_close=list(self._positions.keys()),
            orders_to_cancel=[]
        )
        
        await self._message_bus.publish(emergency_event)
        
    def _record_risk_decision(self, assessment: RiskAssessment):
        """Enregistre une décision de risque"""
        self._risk_decisions.append(assessment)
        
        # Limite l'historique
        if len(self._risk_decisions) > self._max_history_size:
            self._risk_decisions = self._risk_decisions[-self._max_history_size:]
            
        # Met à jour les statistiques
        with self._stats_lock:
            total_evals = self._stats["total_signals_evaluated"]
            if total_evals > 0:
                avg_risk = sum(d.risk_score for d in self._risk_decisions[-100:]) / min(100, len(self._risk_decisions))
                self._stats["avg_risk_score"] = avg_risk
                
    async def _initialize_metrics(self):
        """Initialise les métriques de risque"""
        self._current_capital = self._initial_capital
        self._peak_capital = self._initial_capital
        
    async def _start_monitoring(self):
        """Démarre le monitoring périodique"""
        asyncio.create_task(self._monitoring_loop())
        
    async def _monitoring_loop(self):
        """Boucle de monitoring des risques"""
        while self._running:
            try:
                await self._update_risk_metrics()
                await self._check_emergency_conditions()
                await asyncio.sleep(30)  # Monitoring toutes les 30 secondes
                
            except Exception as e:
                self.logger.error(f"Error in monitoring loop: {e}")
                await asyncio.sleep(60)
                
    async def _update_risk_metrics(self):
        """Met à jour les métriques de risque"""
        try:
            # Calcule le P&L total actuel
            total_pnl = Decimal("0")
            
            with self._positions_lock:
                for symbol, position in self._positions.items():
                    # Calcule P&L de chaque position
                    current_candle = market_data_cache.get_latest_candle(symbol, "5m")
                    if current_candle:
                        current_price = current_candle.close_price
                        entry_price = Decimal(str(position.get("entry_price", current_price)))
                        quantity = Decimal(str(position.get("quantity", 0)))
                        
                        if position.get("side") == "long":
                            pnl = (current_price - entry_price) * quantity
                        else:
                            pnl = (entry_price - current_price) * quantity
                            
                        total_pnl += pnl
                        
            # Met à jour le capital actuel
            self._current_capital = self._initial_capital + total_pnl
            
            # Met à jour le pic et le drawdown
            if self._current_capital > self._peak_capital:
                self._peak_capital = self._current_capital
                self._current_drawdown = Decimal("0")
            else:
                self._current_drawdown = ((self._peak_capital - self._current_capital) / self._peak_capital) * 100
                
            # Met à jour le drawdown maximum
            if self._current_drawdown > self._max_drawdown:
                self._max_drawdown = self._current_drawdown
                
        except Exception as e:
            self.logger.error(f"Error updating risk metrics: {e}")
            
    async def _check_emergency_conditions(self):
        """Vérifie les conditions d'arrêt d'urgence"""
        try:
            # Drawdown critique
            if self._current_drawdown > Decimal(str(self._config.emergency_stop.total_loss_threshold_percent * 100)):
                await self._trigger_emergency_stop(f"Critical drawdown: {self._current_drawdown:.2f}%")
                
            # Perte quotidienne critique
            daily_loss_pct = abs(float(self._daily_pnl)) if self._daily_pnl < 0 else 0
            if daily_loss_pct > self._config.emergency_stop.total_loss_threshold_percent * 100:
                await self._trigger_emergency_stop(f"Critical daily loss: {daily_loss_pct:.2f}%")
                
        except Exception as e:
            self.logger.error(f"Error checking emergency conditions: {e}")
            
    # === MÉTHODES PUBLIQUES ===
    
    def get_risk_status(self) -> Dict[str, Any]:
        """Retourne le statut complet des risques"""
        with self._positions_lock, self._stats_lock:
            return {
                "emergency_stop_active": self._emergency_stop_active,
                "current_capital": float(self._current_capital),
                "current_drawdown_percent": float(self._current_drawdown),
                "max_drawdown_percent": float(self._max_drawdown),
                "total_exposure_percent": float(self._total_exposure),
                "positions_count": len(self._positions),
                "daily_pnl": float(self._daily_pnl),
                "stats": self._stats.copy(),
                "risk_limits": {
                    "max_drawdown": self._limits_config.max_drawdown_percent * 100,
                    "max_daily_loss": self._limits_config.max_daily_loss_percent * 100,
                    "max_total_exposure": self._limits_config.max_total_exposure_percent * 100,
                    "max_positions": self._limits_config.max_positions_count
                }
            }
            
    def get_position_risks(self) -> List[PositionRisk]:
        """Retourne l'analyse de risque de toutes les positions"""
        position_risks = []
        
        with self._positions_lock:
            for symbol, position in self._positions.items():
                # Calcule les métriques de risque pour chaque position
                # (implémentation simplifiée)
                risk = PositionRisk(
                    symbol=symbol,
                    size_percent=float(position.get("size_percent", 0)),
                    current_pnl_percent=0.0,  # À calculer
                    duration_hours=0.0,  # À calculer
                    stop_loss_distance_percent=0.0,  # À calculer
                    correlation_with_portfolio=0.0,  # À calculer
                    max_potential_loss_percent=float(position.get("size_percent", 0))
                )
                position_risks.append(risk)
                
        return position_risks
        
    async def force_emergency_stop(self, reason: str = "Manual trigger"):
        """Force un arrêt d'urgence manuel"""
        await self._trigger_emergency_stop(reason)
        
    def reset_emergency_stop(self):
        """Remet à zéro l'arrêt d'urgence (attention!)"""
        self._emergency_stop_active = False
        self.logger.warning("Emergency stop RESET - Trading will resume")
        
    def is_running(self) -> bool:
        """Vérifie si le gestionnaire de risques fonctionne"""
        return self._running
